import os
from datetime import datetime

class Config:
    def __init__(self, data_name="flower"):
        # network meta params
        self.data_name = data_name
        self.depth_dir = None #depth images path
        self.sparse_txt = None # colmap sparse/0 path
        self.sparse_images = None # images path
        self.python_path = None
        self.scale_factors = [[4, 4]]  # list of pairs (vertical, horizontal) for gradual increments in resolution
        scale_str = f"X{int(self.scale_factors[0][0])}" if self.scale_factors[0][0] == self.scale_factors[0][1] else f"X{int(self.scale_factors[0][0])}X{int(self.scale_factors[0][1])}"
        self.result_path = None
        self.base_change_sfs = []  # list of scales after which the input is changed to be the output (recommended for high sfs)
        self.max_iters = 1000
        self.min_iters = 256
        self.min_learning_rate = 9e-6  # this tells the algorithm when to stop (specify lower than the last learning-rate)
        self.width = 64
        self.depth = 8
        self.output_flip = False  # geometric self-ensemble (see paper)
        self.downscale_method = 'cubic'  # a string ('cubic', 'linear'...), has no meaning if kernel given
        self.upscale_method = 'cubic'  # this is the base interpolation from which we learn the residual (same options as above)
        self.downscale_gt_method = 'cubic'  # when ground-truth given and intermediate scales tested, we shrink gt to wanted size
        self.learn_residual = True  # when true, we only learn the residual from base interpolation
        self.init_variance = 0.1  # variance of weight initializations, typically smaller when residual learning is on
        self.back_projection_iters = [4]  # for each scale num of bp iterations (same length as scale_factors)
        self.random_crop = True
        self.crop_size = 128
        self.batch_size = 8
        self.noise_std = 0.0# adding noise to lr-sons. small for real images, bigger for noisy images and zero for ideal case
        self.init_net_for_each_sf = False  # for gradual sr- should we optimize from the last sf or initialize each time?
        self.cuda = True
        # Params concerning learning rate policy
        self.learning_rate = 0.0001
        self.learning_rate_change_ratio = 1.5  # ratio between STD and slope of linear fit, under which lr is reduced
        self.learning_rate_policy_check_every = 60
        self.learning_rate_slope_range = 256

        # Data augmentation related params
        self.augment_leave_as_is_probability = 0.3
        self.augment_no_interpolate_probability = 0.55
        self.augment_min_scale = 0.5
        self.augment_scale_diff_sigma = 0.25
        self.augment_shear_sigma = 0.1
        self.augment_allow_rotation = True  # recommended false for non-symmetric kernels
        
        # params related to test and display
        self.run_test = True
        self.run_test_every = 200
        self.display_every = 50
        self.name = 'test'
        self.plot_losses = False
        
        timestamp = datetime.now().strftime("%b_%d_%H_%M_%S")

        
        self.create_results_dir = True
        self.input_path = local_dir = os.path.dirname(__file__) + '/test_data'
        self.create_code_copy = True
        self.display_test_results = True
        self.save_results = True
        self.reference = True

        # network meta params
        self.filter_shape = ([[3, 3, 3, self.width]] +
                             [[3, 3, self.width, self.width]] * (self.depth-2) +
                             [[3, 3, self.width, 3]])
