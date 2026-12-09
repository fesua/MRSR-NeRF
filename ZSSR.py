import torch.nn as nn
import torch
import matplotlib.pyplot as plt
import matplotlib.image as img
from configs import Config
from utils import *
import cv2
from vgg import RZSR_DepthGuided
import time
from patch_attention import find_similar_patches_with_distance_example
from tqdm import tqdm
from colmap_reader import ColmapReaderWithDepth
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")
rng = np.random.default_rng(0)

class ZSSR:
    # Basic current state variables initialization / declaration
    kernel = None
    learning_rate = None
    hr_father = None
    lr_son = None
    sr = None
    sf = None
    gt_per_sf = None
    final_sr = None
    hr_fathers_sources = []

    # Output variables initialization / declaration
    reconstruct_output = None
    train_output = None
    output_shape = None

    # Counters and logs initialization
    iter = 0
    base_sf = 1.0
    base_ind = 0
    sf_ind = 0
    mse = []
    mse_rec = []
    interp_rec_mse = []
    interp_mse = []
    mse_steps = []
    loss = []
    learning_rate_change_iter_nums = []
    fig = None

    # Network tensors (all tensors end with _t to distinguish)
    learning_rate_t = None
    lr_son_t = None
    hr_father_t = None
    filters_t = None
    layers_t = None
    net_output_t = None
    loss_t = None
    train_op = None
    init_op = None

    # Parameters related to plotting and graphics
    plots = None
    loss_plot_space = None
    lr_son_image_space = None
    hr_father_image_space = None
    out_image_space = None

    def __init__(self, input_img, depth_dir=None, conf=Config(), ground_truth=None, kernels=None, ground_img=None):
        self.conf = conf
        self.cuda = conf.cuda
        # for searching nearby camera
        self.id = os.path.basename(input_img)
        self.batch_size = conf.batch_size
        self.Reference = conf.reference
        self.sparse_txt = conf.sparse_txt
        self.sparse_images = conf.sparse_images
        self.patch_size = (conf.crop_size, conf.crop_size)
        self.colmap = ColmapReaderWithDepth(self.sparse_txt)
        self.depth_dir = depth_dir
        base_name = os.path.splitext(self.id)[0]

        possible_extensions = ['.png', '.JPG', '.jpg', '.jpeg']

        found_path = None
        for ext in possible_extensions:
            candidate_path = os.path.join(self.depth_dir, f"{base_name}{ext}")
            if os.path.exists(candidate_path):
                found_path = candidate_path
                break 

        self.target_depth = found_path

        self.str_input_img = str(input_img)
        if type(input_img) is not str:
            self.input_rgb = input_img
        else:
            self.input_rgb = ((cv2.cvtColor(
                (cv2.imread(input_img, cv2.IMREAD_COLOR)), cv2.COLOR_BGR2RGB)).astype(np.float32)) / 255.
            self.full_size = self.input_rgb.shape

        if depth_dir != None:
            if type(self.target_depth) is not str:
                self.depth = self.target_depth
            else:
                self.depth = cv2.imread(self.target_depth, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.
                self.depth = 1.0 - self.depth
            
            rgb_height, rgb_width = self.input_rgb.shape[:2]
            depth_height, depth_width = self.depth.shape
            
            if (depth_height != rgb_height) or (depth_width != rgb_width):
                print(f"Resizing depth from ({depth_height}, {depth_width}) to match RGB ({rgb_height}, {rgb_width})")
                if depth_height > rgb_height or depth_width > rgb_width:
                    self.depth = cv2.resize(self.depth, (rgb_width, rgb_height), interpolation=cv2.INTER_AREA)
            
            self.global_depth = self.colmap.get_global_depth_z(self.id, self.depth)  # (H, W)
            
            if self.global_depth.shape[:2] != (rgb_height, rgb_width):
                print(f"Warning: global_depth shape {self.global_depth.shape} doesn't match RGB shape {(rgb_height, rgb_width)}")
                self.global_depth = cv2.resize(self.global_depth, (rgb_width, rgb_height), interpolation=cv2.INTER_LINEAR)
            
            self.input = np.concatenate([self.input_rgb, self.global_depth[..., np.newaxis]], axis=-1)
        else:
            print("No Depth Image")
        
        self.hhh = self.input.shape[0]
        self.www = self.input.shape[1]
        self.shift = []
        fake_width = self.www
        fake_height = self.hhh
        while(1):
            if fake_height % 16 == 0 and fake_width % 16 == 0:
                break
            elif fake_height % 16 != 0:
                fake_height += 1
            elif fake_width % 16 != 0 :
                fake_width += 1
        self.fake_input = np.zeros((fake_height,fake_width,4),dtype=np.float64)
        self.fake_input[:self.hhh,:self.www,:] = self.input

        self.Y = False

        # input is ndarray
        # For evaluation purposes, ground-truth image can be supplied.
        self.gt = ground_truth if type(ground_truth) is not str else img.imread(ground_truth)
        # gt is ndarray
        # Preprocess the kernels. (see function to see what in includes).
        self.kernels = preprocess_kernels(kernels, conf)


        # downsample kernel custom
        # Prepare TF default computational graph
        # declare model here severs as initial model
        self.model = RZSR_DepthGuided(self.Y)

        # Initialize network weights and meta parameters
        self.init_parameters()

        # The first hr father source is the input (source goes through augmentation to become a father)
        # Later on, if we use gradual sr increments, results for intermediate scales will be added as sources.
        self.hr_fathers_sources = [self.fake_input]

        # We keep the input file name to save the output with a similar name. If array was given rather than path
        # then we use default provided by the configs
        self.file_name = input_img if type(input_img) is str else conf.name
        if self.Reference:
            self.precompute_similar_patches()


    def run(self):
        # Run gradually on all scale factors (if only one jump then this loop only happens once)
        for self.sf_ind, (sf, self.kernel) in enumerate(zip(self.conf.scale_factors, self.kernels)):
            print('** Start training for sf=', sf, ' **')
            if np.isscalar(sf):
                sf = [sf, sf]
            self.sf = np.array(sf) / np.array(self.base_sf)
            self.output_shape = np.uint(np.ceil(np.array(self.fake_input.shape[0:2]) * sf))
            print('input shape', self.fake_input.shape)
            self.init_parameters()
            
            self.model = self.model.to(device)

            print('train start')
            train_start = time.time()
            self.train_MINE_batch()
            train_end = time.time()
            self.train_time = train_end-train_start
            print('train end.... time : %.2f'%(self.train_time))

            test_start = time.time()
            # post_processed_output = self.final_test()
            post_processed_output = self.forward_pass_batch(self.input)
            test_end = time.time()
            self.test_time = test_end-test_start
            print('test complete.... time : %.2f'%(self.test_time))

            self.hr_fathers_sources.append(post_processed_output)

            # In some cases, the current output becomes the new input. If indicated and if this is the right scale to
            # become the new base input. all of these conditions are checked inside the function.
            self.base_change()

            post_processed_output = post_processed_output[:self.conf.scale_factors[0][1]*self.hhh,:self.conf.scale_factors[0][0]*self.www,:]

            # Save the final output if indicated
            if self.conf.save_results:
                os.makedirs(self.conf.result_path, exist_ok=True)
                
                original_filename = os.path.splitext(os.path.basename(self.file_name))[0]
                
                output_filename = f'{original_filename}.png'
                
                save_path = os.path.join(self.conf.result_path, output_filename)
                
                plt.imsave(save_path, post_processed_output, vmin=0, vmax=1)
                print(f"Result saved to: {save_path}")

            print('** Done training for sf=', sf, ' **')

        # Return the final post processed output.
        return post_processed_output

    def init_parameters(self):
        # Sometimes we only want to initialize some meta-params but keep the weights as they were
        # no need to init weight, done as model declaration
        # Initialize all counters etc
        # no need to change. For record here
        self.loss = [None] * self.conf.max_iters
        self.mse, self.mse_rec, self.interp_mse, self.interp_rec_mse, self.mse_steps = [], [], [], [], []
        self.iter = 0
        self.learning_rate = self.conf.learning_rate
        self.learning_rate_change_iter_nums = [0]

        # Downscale ground-truth to the intermediate sf size (for gradual SR).
        # This only happens if there exists ground-truth and sf is not the last one (or too close to it).
        # We use imresize with both scale and output-size, see comment in forward_backward_pass.
        # noinspection PyTypeChecker
        # scale_factor[-1] means the ground truth
        # hence sf/conf.scale_factors[-1] = 1.5/2, the target size for gt.
        if self.gt_per_sf != None:
            self.gt_per_sf = (imresize(self.gt,
                                       scale_factor=self.sf / self.conf.scale_factors[-1],
                                       output_shape=self.output_shape,
                                       kernel=self.conf.downscale_gt_method)
                              if (self.gt is not None and
                                  self.sf is not None and
                                  np.any(np.abs(self.sf - self.conf.scale_factors[-1]) > 0.01))
                            else self.gt)


    def forward_backward_pass_batch(self, lr_sons, hr_fathers, references, criterion, optimizer):

        os.makedirs('temp_train', exist_ok=True)

        batch_size = len(lr_sons)
        
        interpolated_lr_sons = []
        processed_hr_fathers = []
        processed_references = []
        
        for i in range(batch_size):
            hr_father = hr_fathers[i].copy()
            interpolated_lr_son = imresize(lr_sons[i], self.sf, hr_father.shape, self.conf.upscale_method)
            reference = references
            interpolated_reference = imresize(reference[i], self.sf, hr_father.shape, self.conf.upscale_method)
            
            interpolated_lr_sons.append(interpolated_lr_son)
            processed_hr_fathers.append(hr_father)
            processed_references.append(interpolated_reference)
        lr_sons_tensor = torch.stack([torch.Tensor(img).permute(2, 0, 1) for img in interpolated_lr_sons], dim=0)
        hr_fathers_tensor = torch.stack([torch.Tensor(img).permute(2, 0, 1) for img in processed_hr_fathers], dim=0)
        references_tensor = torch.stack([torch.Tensor(img).permute(2, 0, 1) for img in processed_references], dim=0)
        
        lr_sons_tensor.requires_grad_()
        
        hr_fathers_tensor = hr_fathers_tensor.to(device)
        lr_sons_tensor = lr_sons_tensor.to(device)
        references_tensor = references_tensor.to(device)
        
        train_output, att_maps_batch = self.model(lr_sons_tensor, references_tensor)
        
        loss = criterion(hr_fathers_tensor[:, :3, :, :], train_output)

        border_width = 0

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        self.loss[self.iter] = loss.item()

        return np.clip(train_output.cpu().detach().numpy(), 0, 1)
    

    def forward_pass_batch(self, lr_son):
        os.makedirs('temp', exist_ok=True)
        
        [M, N, _] = lr_son.shape
        output = np.zeros((int(self.conf.scale_factors[0][1] * M), int(self.conf.scale_factors[0][0] * N), 3), dtype=np.float64)
        divide = np.zeros((int(self.conf.scale_factors[0][1] * M), int(self.conf.scale_factors[0][0] * N), 3), dtype=np.float64)
        ones = np.ones((self.conf.crop_size, self.conf.crop_size, 3))

        patch_info = []
        
        patch_rows = range(0, M, int(self.conf.crop_size/(4*self.conf.scale_factors[0][1])))
        patch_cols = range(0, N, int(self.conf.crop_size/(4*self.conf.scale_factors[0][1])))

        patch_rows = tqdm(patch_rows, desc="Collecting patches (rows)", leave=False)
        
        for i in patch_rows:
            for j in patch_cols:
                if i + int(self.conf.crop_size/self.conf.scale_factors[0][1]) > M and j + int(self.conf.crop_size/self.conf.scale_factors[0][0]) > N:
                    k = lr_son[M - int(self.conf.crop_size/self.conf.scale_factors[0][1]):M, N - int(self.conf.crop_size/self.conf.scale_factors[0][0]):N]
                    yyyyy = int(M - int(self.conf.crop_size/self.conf.scale_factors[0][1]))
                    xxxxx = int(N - int(self.conf.crop_size/self.conf.scale_factors[0][0]))
                elif i + int(self.conf.crop_size/self.conf.scale_factors[0][0]) > M:
                    k = lr_son[M - int(self.conf.crop_size/self.conf.scale_factors[0][0]):M, j:j + int(self.conf.crop_size/self.conf.scale_factors[0][1])]
                    yyyyy = int(M - int(self.conf.crop_size/self.conf.scale_factors[0][0]))
                    xxxxx = int(j)
                elif j + int(self.conf.crop_size/self.conf.scale_factors[0][1]) > N:
                    k = lr_son[i:i + int(self.conf.crop_size/self.conf.scale_factors[0][1]), N - int(self.conf.crop_size/self.conf.scale_factors[0][0]):N]
                    yyyyy = int(i)
                    xxxxx = int(N - int(self.conf.crop_size/self.conf.scale_factors[0][1]))
                else:
                    k = lr_son[i:i + int(self.conf.crop_size/self.conf.scale_factors[0][0]), j:j + int(self.conf.crop_size/self.conf.scale_factors[0][1])]
                    yyyyy = int(i)
                    xxxxx = int(j)
                
                if self.Reference == True:
                    patch = self.get_similar_patch(yyyyy, xxxxx)
                    H, W = patch.shape[:2]
                    patch = patch[:H // 2, :W // 2]
                else:
                    patch = None
                
                hr_cousin = imresize(patch, self.sf, (self.conf.crop_size, self.conf.crop_size), self.conf.upscale_method)
                interpolated_lr_son = imresize(k, self.sf, (self.conf.crop_size, self.conf.crop_size), self.conf.upscale_method)
                
                test_input = interpolated_lr_son
                if hr_cousin is not None and len(patch) != 0:
                    test_reference = hr_cousin.copy()
                else:
                    test_reference = interpolated_lr_son.copy()
                
                patch_info.append(((yyyyy, xxxxx), test_input, test_reference))
        
        num_patches = len(patch_info)
        batch_size = self.batch_size
        batch_indices = range(0, num_patches, batch_size)
        batch_indices = tqdm(batch_indices, desc="Processing batches", total=(num_patches + batch_size - 1) // batch_size)
        
        patch_counter = 0
        
        for start_idx in batch_indices:

            end_idx = min(start_idx + batch_size, num_patches)
            batch_size_actual = end_idx - start_idx
            
            if hasattr(batch_indices, 'set_postfix'):
                batch_indices.set_postfix({
                    'batch': f"{start_idx//batch_size+1}/{(num_patches+batch_size-1)//batch_size}",
                    'size': batch_size_actual
                })
            
            batch_data = patch_info[start_idx:end_idx]
            
            inputs_batch = torch.zeros(batch_size_actual, 4, self.conf.crop_size, self.conf.crop_size)
            refs_batch = torch.zeros(batch_size_actual, 4, self.conf.crop_size, self.conf.crop_size)

            inputs_np_list = []
            refs_np_list = []

            for idx, (_, input_data, ref_data) in enumerate(batch_data):
                inputs_batch[idx] = torch.from_numpy(input_data.transpose(2, 0, 1))
                refs_batch[idx] = torch.from_numpy(ref_data.transpose(2, 0, 1))
                
                inputs_np_list.append(input_data)
                refs_np_list.append(ref_data)
            
            inputs_batch = inputs_batch.to(device)
            refs_batch = refs_batch.to(device)

            with torch.no_grad():
                sr_outputs, att_maps_batch = self.model(inputs_batch, refs_batch)
            
            outputs_np = sr_outputs.cpu().detach().numpy().transpose(0, 2, 3, 1)

            for idx, ((yyyyy, xxxxx), _, _) in enumerate(batch_data):
                output_patch = np.clip(outputs_np[idx], 0, 1)
                
                y_start = int(self.conf.scale_factors[0][1] * yyyyy)
                y_end = y_start + self.conf.crop_size
                x_start = int(self.conf.scale_factors[0][0] * xxxxx)
                x_end = x_start + self.conf.crop_size
                
                divide[y_start:y_end, x_start:x_end] += ones
                output[y_start:y_end, x_start:x_end] += output_patch
                
                if (patch_counter % 10) == 0:
                    inp_b1   = inputs_batch[idx:idx+1, :3]          # (1,3,H,W)
                    out_b1   = sr_outputs[idx:idx+1]                # (1,3,H,W)
                    delta_b1 = (out_b1 - inp_b1) / self.model.residual_alpha
                patch_counter += 1
        
        output = np.divide(output, divide)
        return output
    
    def learning_rate_policy(self):
        # fit linear curve and check slope to determine whether to do nothing, reduce learning rate or finish
        if (not (1 + self.iter) % self.conf.learning_rate_policy_check_every
                and self.iter - self.learning_rate_change_iter_nums[-1] > self.conf.min_iters
                and len(self.mse_steps) >= self.conf.learning_rate_slope_range // self.conf.run_test_every):
            try:
                # noinspection PyTupleAssignmentBalance
                [slope, _], [[var, _], _] = np.polyfit(self.mse_steps[-(self.conf.learning_rate_slope_range //
                                                                    self.conf.run_test_every):],
                                                    self.mse_rec[-(self.conf.learning_rate_slope_range //
                                                                    self.conf.run_test_every):],
                                                    1, cov=True)

                # We take the the standard deviation as a measure
                std = np.sqrt(var)

                # Verbose
                print('slope: ', slope, 'STD: ', std)

                # Determine learning rate maintaining or reduction by the ration between slope and noise
                if -self.conf.learning_rate_change_ratio * slope < std:
                    self.learning_rate /= 2
                    print("learning rate updated: ", self.learning_rate)

                    # Keep track of learning rate changes for plotting purposes
                    self.learning_rate_change_iter_nums.append(self.iter)
            except np.linalg.LinAlgError as e:
                pass

    def train_MINE_batch(self):
        criterion = nn.L1Loss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        self.loss = {}
        
        iterations = range(self.conf.max_iters)

        for self.iter in iterations:
            hr_fathers = []
            lr_sons = []
            references = []
            
            for _ in range(self.batch_size):
                # leave_as_is_probbability=1 is no augmentation
                hr_father, shift, _, _ = My_random_augment(
                    img=self.hr_fathers_sources[0], 
                    crop_size=self.conf.crop_size, 
                    leave_as_is_probability=1
                )

                lr_son = self.father_to_son(hr_father)
                if self.Reference:
                    reference = self.get_similar_patch(shift[1], shift[0])
                    reference = self.father_to_son(reference)
                else:
                    reference = lr_son.copy()
                hr_fathers.append(hr_father)
                lr_sons.append(lr_son)
                references.append(reference)
            

            self.train_outputs = self.forward_backward_pass_batch(
                lr_sons, 
                hr_fathers, 
                references, 
                criterion, 
                optimizer
            )

            if not self.iter % self.conf.display_every:
                print('sf:', self.sf * self.base_sf, ', iteration: ', self.iter, ', loss:  %.7f'% self.loss[self.iter])
                
            self.learning_rate_policy()
            
            if self.learning_rate < self.conf.min_learning_rate:
                break
            
            # if self.iter!=0 and self.iter % 200== 0:
            #     post_processed_output = self.reconstruct_output
            #     post_processed_output = post_processed_output[:self.conf.scale_factors[0][1]*self.hhh,:self.conf.scale_factors[0][0]*self.www,:]
            #     plt.imsave("%s/output/%s_%05d_final_test_result.png" % (self.conf.result_path, os.path.basename(self.file_name)[:-4],self.iter), post_processed_output, vmin=0, vmax=1)

    def father_to_son(self, hr_father):
        lr_son = imresize(hr_father, 1.0 / self.sf, kernel=self.kernel)
        rand_noise_patch = np.clip(
            lr_son + rng.standard_normal(lr_son.shape) * self.conf.noise_std,
            0, 1
        )
        real_lr = rand_noise_patch
        return real_lr

    def base_change(self):
        # If there is no base scale large than the current one get out of here
        if len(self.conf.base_change_sfs) < self.base_ind + 1:
            return

        # Change base input image if required (this means current output becomes the new input)
        if abs(self.conf.scale_factors[self.sf_ind] - self.conf.base_change_sfs[self.base_ind]) < 0.001:
            if len(self.conf.base_change_sfs) > self.base_ind:
                # The new input is the current output
                self.input = self.final_sr

                # The new base scale_factor
                self.base_sf = self.conf.base_change_sfs[self.base_ind]

                # Keeping track- this is the index inside the base scales list (provided in the config)
                self.base_ind += 1

            print('base changed to %.2f' % self.base_sf)

    def precompute_similar_patches(self):
        print("Precomputing patches and similar patches...")
        start_time = time.time()
        
        [M, N, _] = self.hr_fathers_sources[0].shape
        
        stride_y = self.conf.crop_size // 4
        stride_x = self.conf.crop_size // 4
        
        self.patches_cache = {}
        self.similar_patches_cache = {}
        self.similar_patches_metadata = {}
        self.depth_patches_cache = {}
        self.rgbd_patches_cache = {}

        self.grid_stride_y = stride_y
        self.grid_stride_x = stride_x
        self.grid_height = (M - self.conf.crop_size) // stride_y + 1
        self.grid_width = (N - self.conf.crop_size) // stride_x + 1
        
        self.patch_grid = [[None for _ in range(self.grid_width)] for _ in range(self.grid_height)]
        
        patch_positions = []
        for grid_y in range(self.grid_height):
            for grid_x in range(self.grid_width):
                i = grid_y * stride_y
                j = grid_x * stride_x
                
                if i + self.conf.crop_size <= M and j + self.conf.crop_size <= N:
                    position = (i, j)
                    patch_positions.append(position)
                    
                    self.patch_grid[grid_y][grid_x] = position
        
        for pos in tqdm(patch_positions, desc="Extracting patches"):
            i, j = pos
            self.patches_cache[pos]= self.hr_fathers_sources[0][i:i + self.conf.crop_size, j:j + self.conf.crop_size].copy()

        
        count = 0
        if self.Reference:
            print(f"Finding similar patches using external references...")
            for pos in tqdm(patch_positions, desc="Computing similarities"):
                i, j = pos
                patch = self.patches_cache[pos]
                result = find_similar_patches_with_distance_example(patch, self.id, self.sparse_txt, self.sparse_images, self.patch_size, self.full_size)
                
                if result is not None:
                    # Reference patch found
                    ref_patch = result['patch']
                    if ref_patch.dtype == np.uint8 or patch.max() > 1.0:
                        ref_patch = ref_patch.astype(np.float32) / 255.0
                    
                    self.similar_patches_cache[pos] = ref_patch
                    self.similar_patches_metadata[pos] = {
                        'image_name': result['image_name'],
                        'image_path': result.get('image_path', ''),
                        'position': result['position'],
                        'region': result['region']
                    }
                    
                    base_name = os.path.splitext(result['image_name'])[0]

                    possible_extensions = ['.png', '.JPG', '.jpg', '.jpeg']

                    found_path = None
                    for ext in possible_extensions:
                        candidate_path = os.path.join(self.depth_dir, f"{base_name}{ext}")
                        if os.path.exists(candidate_path):
                            found_path = candidate_path
                            break

                    depth_path = found_path
                    ref_depth = cv2.imread(depth_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.
                    ref_depth = 1.0 - ref_depth


                    ref_y, ref_x = result['position']
                    global_depth = self.colmap.get_global_depth_z(result['image_name'], ref_depth)  # (H, W)
                    patch_global_depth = global_depth[ref_y:ref_y + self.conf.crop_size, ref_x:ref_x + self.conf.crop_size]

                    # depth_patch = ref_depth[ref_y:ref_y + self.conf.crop_size, ref_x:ref_x + self.conf.crop_size].copy()
                    depth_patch = patch_global_depth.copy()
                    self.depth_patches_cache[pos] = depth_patch

                    # Concat
                    try:
                        if depth_patch is not None:
                            rgbd_patch = np.concatenate([ref_patch, depth_patch[..., np.newaxis]], axis=-1)
                            self.rgbd_patches_cache[pos] = rgbd_patch
                        else:
                            print(f"Warning: No depth found for reference patch at {pos}. Skipping RGBD concatenation.")
                            exit()
                    except Exception as e:
                        # import pdb;pdb.set_trace()
                    count += 1
                else:
                    self.similar_patches_cache[pos] = self.patches_cache[pos]
                    self.similar_patches_metadata[pos] = {
                        'image_name': 'current_view',
                        'position': (j, i),
                        'region': (j, i, j + self.conf.crop_size, i + self.conf.crop_size)
                    }
                    self.rgbd_patches_cache[pos] = self.similar_patches_cache[pos]
        
        elapsed_time = time.time() - start_time
        print(f"Precomputation completed in {elapsed_time:.2f} seconds")
        print(f"Total cached patches: {len(self.patches_cache)}")
        print(f"Reference patches found: {count}")

    def get_similar_patch(self, pos_y, pos_x):
        grid_y = int(pos_y / self.grid_stride_y)
        grid_x = int(pos_x / self.grid_stride_x)
        
        grid_y = max(0, min(grid_y, self.grid_height - 1))
        grid_x = max(0, min(grid_x, self.grid_width - 1))
        
        patch_pos = (grid_y * self.grid_stride_y, grid_x * self.grid_stride_x)
        
        if patch_pos in self.rgbd_patches_cache:
            return self.rgbd_patches_cache[patch_pos]
        else:
            print(f"Error: RGBD patch not found for position {patch_pos}")
            exit()
