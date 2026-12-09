import os
from dataclasses import dataclass, field
from tqdm import tqdm
import copy
import pathlib
import random
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn

import threestudio
from threestudio.systems.base import BaseLift3DSystem
from threestudio.utils.misc import cleanup, get_device
from threestudio.utils.ops import binary_cross_entropy, dot
from threestudio.utils.perceptual import PerceptualLoss
from threestudio.utils.typing import *
from threestudio.utils.criterion import PSNR, NIQE

import matplotlib.pyplot as plt
import matplotlib.animation as animation

from threestudio.utils.sr_esrnet import SFTNet, default_init_weights

from pytorch3d.structures import Pointclouds
from pytorch3d.vis.plotly_vis import AxisArgs, plot_batch_individually, plot_scene
from pytorch3d.renderer import (
    PointsRasterizationSettings,
    AlphaCompositor,
    rasterize_points,
)
from pytorch3d.renderer.points.rasterizer import PointFragments
import lpips
from patch_attention import find_similar_patches_with_distance_example
@threestudio.register("nerf_rzsr-system")
class NerfDiffuSR(BaseLift3DSystem):
    @dataclass
    class Config(BaseLift3DSystem.Config):
        scene_name: str = "fortress"
        dynamic_ray_sampling: bool = True
        batch_size: int = 256
        max_batch_size: int = 8192
        vis: bool = False
        vis_interval: int = 100
        vis_save_interval: int = 5000
        use_ray_correlator: bool = False
        supersample: bool = False
        patch_size: int = 128
        use_lr_renders: bool = False
        start_sr_step: int = 0
        num_sr_steps: int = 0
        num_sync_steps: int = 1
        sr_batch_size: int = 1
    cfg: Config

    def configure(self):
        torch.set_float32_matmul_precision('medium') # test

        print(f"Configuring geometry,material,background,renderer")
        # create geometry, material, background, renderer
        super().configure()
        self.criterions = {
            'psnr': PSNR(),
            'niqe': NIQE()
        }
        self.id = None
        self.validation_step_psnr = []
        self.test_step_psnr = []
        self.validation_step_niqe = []
        self.test_step_niqe = []
        self.test_step_lpips3 = []
        self.test_step_lpips15 = []
        
        scene_name = getattr(self.cfg, 'scene_name', 'fortress')
        self.hr_path = None

        print(f"Using scene: {scene_name}, HR path: {self.hr_path}")

        # lpips loss
        self.loss_fn_lpips = lpips.LPIPS(net='vgg').to(self.device)


    def forward(self, batch: Dict[str, Any], render_latent=False, render_image=True, supersample=False) -> Dict[str, Any]:
        # print(f"In forward step!")

        assert (render_latent or render_image), f"Must render either latents or image or both!"

        render_out = self.renderer(render_latent=render_latent, render_image=render_image, supersample=supersample, **batch)
        return {
            **render_out,
        }
    
    def setup(self,stage):
        if stage == 'fit':
            self.train_dataset = self.trainer.datamodule.train_dataset
            
            import glob
            import torchvision.transforms as T
            from PIL import Image
            
            sr_image_files = sorted(glob.glob(os.path.join(self.hr_path, "*.png")))

            temp_img = Image.open(sr_image_files[0])
            sr_H, sr_W = temp_img.height, temp_img.width

            all_sr_rays = []
            to_tensor = T.ToTensor()
            for img_path in tqdm(sr_image_files, desc="Loading custom SR images"):
                img = Image.open(img_path).convert("RGB")

                all_sr_rays.append(to_tensor(img).permute(1, 2, 0).reshape(-1, 3)) 
            
            self.train_dataset.rays = torch.stack(all_sr_rays, dim=0).to('cpu')
            print(f"train_dataset.rays successfully updated with {len(sr_image_files)} SR images.")
            
            self.train_dataset.img_wh_base = (sr_W, sr_H)
            self.train_dataset.img_wh = (sr_W, sr_H)

            self.renderer.resolution = (sr_H, sr_W)


            w,h = self.train_dataset.img_wh_base
            n = len(self.train_dataset.rays)

            # background colors
            self.default_image_background = torch.zeros([3],device=self.train_dataset.rank).flatten() #[3]]

            # get initial ray/sample sizes
            self.train_num_rays = self.cfg.batch_size
            self.train_num_samples = self.cfg.batch_size * self.cfg.renderer.num_samples_per_ray

            self.stage = 'sync'

            self.apply_mask = self.train_dataset.apply_mask

    def apply_background(self, render, opacity, gt, mask, bg_color):
        render = render + bg_color * (1.0 - opacity)
        gt = gt * mask + bg_color * (1.0 - mask)
        return render, gt

    def training_step(self, batch, batch_idx):

        self.stage = 'sync'

        # sync stage
        if self.stage == 'sync':
            idx = random.randint(0,len(self.train_dataset.poses)-1)  
            batch = self.train_dataset.sample_rays(strategy='random', 
                                                   idx=idx,
                                                   batch_size=self.train_num_rays, 
                                                   supersample=self.cfg.supersample)

            out = self(batch, supersample=self.cfg.supersample)

            # apply latent bg masking
            if self.apply_mask:
                random_bg = torch.rand(3,device=self.device) #[0,1]
                out['comp_rgb'], batch['rgb'] = self.apply_background(render=out['comp_rgb'], #{NHWC}
                                                    opacity=out['opacity'],
                                                    gt=batch['rgb'], #[NHWC]
                                                    mask=batch['fg_mask'],
                                                    bg_color=random_bg,
                                                    )

            # dynamic ray sampling (only for random ray sampler)
            if self.cfg.dynamic_ray_sampling:
                train_num_rays = int(self.train_num_rays * self.train_num_samples / out['num_samples'])        
                self.train_num_rays = min(int(self.train_num_rays * 0.9 + train_num_rays * 0.1), self.cfg.max_batch_size)
                self.log('train/num_rays', torch.tensor([self.train_num_rays],dtype=torch.float32), prog_bar=True)

            # backward
            loss = 0.0
            loss_rgb = F.smooth_l1_loss(out['comp_rgb'][out['rays_valid'][...,0]], batch['rgb'][out['rays_valid'][...,0]])
            self.log('train/loss_rgb', loss_rgb, prog_bar=True)
            loss += loss_rgb * self.C(self.cfg.loss.lambda_rgb)


        return {
            'loss': loss
        }
    
    def evaluate(self, batch, batch_idx, image_filename, stage):

        self.default_image_background = torch.zeros([3],device=self.device).flatten() #[3]]
        batch = self.dataset.sample_rays(idx=batch_idx, supersample=self.cfg.supersample)
        out = self(batch, render_latent=False, render_image=True, supersample=self.cfg.supersample)
        W, H = self.dataset.img_wh
        # W4, H4 = int(W*4), int(H*4)

        # decode rendered latents
        comp_rgb = out['comp_rgb'].reshape(1,H,W,3)
        # depth = out['depth'].reshape(1,H,W,1) #[1,128,128,1]

        # apply bg mask
        # lr_comp_rgb = F.interpolate(comp_rgb.movedim(-1,1), scale_factor=0.25, mode='bilinear', align_corners=False).movedim(1,-1)
        comp_rgb = comp_rgb.clamp(0,1) 
        # interpolate to SR resolution
        gt_rgb = batch['rgb'].reshape(1,H,W,3)
        # lr_gt_rgb = F.interpolate(gt_rgb.movedim(-1,1), scale_factor=0.25, mode='bilinear', align_corners=False).movedim(1,-1)
        gt_rgb = gt_rgb.clamp(0,1)

        if self.dataset.apply_mask:
            mask = batch['fg_mask'].reshape(1,H,W,1)
            comp_rgb = mask * comp_rgb + (1.0-mask) * self.default_image_background     
            gt_rgb = mask * gt_rgb + (1.0-mask) * self.default_image_background     

        psnr = self.criterions['psnr'](comp_rgb, gt_rgb) # sr space psnr
        # psnr = self.criterions['psnr'](lr_comp_rgb, lr_gt_rgb) # lr space psnr
        niqe = self.criterions['niqe'](comp_rgb) # sr space niqe
        # niqe = self.criterions['niqe'](lr_comp_rgb) # sr space niqe

        # psnr = torch.zeros(1)
        # niqe =torch.zeros(1)
        
 
        if stage == 'val':
            plt.imsave(self.get_save_path("sr_"+image_filename), comp_rgb[0].detach().cpu().numpy())
            # depth_np = depth[0].detach().cpu().numpy().squeeze()
            # plt.imsave(self.get_save_path("depth_"+image_filename), depth_np, cmap='gray') 
            return psnr, niqe
        
        if stage == 'test':
            
            self.save_image_grid(image_filename, [
            #     # {'type': 'rgb', 'img': gt_rgb.view(H, W, 3), 'kwargs': {'data_format': 'HWC'}},
                {'type': 'rgb', 'img': comp_rgb.view(H,W,3), 'kwargs': {'data_format': 'HWC'}},
            #     {'type': 'grayscale', 'img': out['depth'].view(H, W), 'kwargs': {}},
            ])
            with torch.no_grad():
                # Warped LPIPS ()
                pcl_xyz = out['pcl_xyz']
                pcl_rgb = out['comp_rgb']

                if self.dataset.apply_mask:
                    inlier_mask = mask.reshape(-1).to(torch.bool) #out['rays_valid'][...,0]
                    pcl_xyz = pcl_xyz[inlier_mask]
                    pcl_rgb = pcl_rgb[inlier_mask]
                    
                pcl_xyz = pcl_xyz.reshape(-1,3).to(torch.float32)
                pcl_rgb = pcl_rgb.reshape(-1,3).to(torch.float32)

                lpips3 = self.warped_lpips(pcl_xyz, pcl_rgb,batch_idx,3)[...,0]
                # lpips15 = self.warped_lpips(pcl_xyz, pcl_rgb,batch_idx,15)[...,0]

                # lpips3 = torch.zeros(1)
                lpips15 = torch.zeros(1)

                return psnr, niqe, lpips3, lpips15


    def save_all_gt_sr_comparisons(self):
        print(f"\n=== Final GT-SR Comparison (Step {self.global_step}) ===")
        
        save_dir = self.get_save_path("depth")
        os.makedirs(save_dir, exist_ok=True)
        
        w, h = self.train_dataset.img_wh
        
        self.renderer.training = False
        
        for train_idx in tqdm(range(len(self.train_dataset.poses))):
            # GT
            # gt = self.train_dataset.orig_rays[train_idx].reshape(h, w, 3).cpu().numpy()
            
            with torch.no_grad():
                batch = self.train_dataset.sample_rays(
                    strategy='full', 
                    idx=train_idx,
                    supersample=self.cfg.supersample
                )
                
                out = self(batch, render_image=True, supersample=self.cfg.supersample)
                sr = out['comp_rgb'].reshape(h, w, 3).detach().cpu().numpy()
                depth = out['depth'].reshape(1,h,w,1)
            
            # gt = np.clip(gt, 0, 1)
            sr = np.clip(sr, 0, 1)
            depth_np = depth[0].detach().cpu().numpy().squeeze()  # [H,W] 형태로 변환
            
            # gt_filename = f"depth/gt_idx{train_idx:03d}.png"
            sr_filename = f"final_comparison/sr_idx{train_idx:03d}.png"
            depth_filename = f"depth/depth_idx{train_idx:03d}.png"

            # plt.imsave(self.get_save_path(gt_filename), gt)
            plt.imsave(self.get_save_path(sr_filename), sr)
            plt.imsave(self.get_save_path(depth_filename), depth_np, cmap='gray') 
        
        self.renderer.training = True

    def validation_step(self, batch, batch_idx):
        idx = random.randint(0,len(self.dataset.poses)-1)  
        psnr, niqe = self.evaluate(batch, idx, image_filename=f"val/it{self.global_step}-{batch_idx}.png", stage='val')
        self.validation_step_psnr.append(psnr)
        self.validation_step_niqe.append(niqe)
        


    def test_step(self, batch, batch_idx): 
        # self.save_all_gt_sr_comparisons()
        # import sys
        # sys.exit(0)
        psnr, niqe, lpips3, lpips15 = self.evaluate(batch, batch_idx, image_filename=f"test/it{self.global_step}-{batch_idx}.png", stage='test')
        self.test_step_lpips3.append(lpips3)
        self.test_step_lpips15.append(lpips15)      
        self.log('test/lpips3', lpips3, prog_bar=True, rank_zero_only=True)         
        self.log('test/lpips15', lpips15, prog_bar=True, rank_zero_only=True)        

        self.test_step_psnr.append(psnr)
        self.test_step_niqe.append(niqe)
        self.log('test/psnr', psnr, prog_bar=True, rank_zero_only=True)         
        self.log('test/niqe', niqe, prog_bar=True, rank_zero_only=True)     


    def on_validation_epoch_end(self):
        psnr = torch.stack(self.validation_step_psnr)
        psnr = torch.mean(psnr)
        self.log('val/psnr', psnr, prog_bar=True, rank_zero_only=True)      
        self.validation_step_psnr.clear()  # free memory

        niqe = torch.stack(self.validation_step_niqe)
        niqe = torch.mean(niqe)
        self.log('val/niqe', niqe, prog_bar=True, rank_zero_only=True)      
        self.validation_step_niqe.clear()  # free memory


    def on_test_epoch_end(self):
        # self.save_all_gt_sr_comparisons()
        psnr = torch.stack(self.test_step_psnr)
        psnr = torch.mean(psnr)
        self.log('test/psnr', psnr, prog_bar=True, rank_zero_only=True)    
        self.test_step_psnr.clear()  # free memory

        niqe = torch.stack(self.test_step_niqe)
        niqe = torch.mean(niqe)
        self.log('test/niqe', niqe, prog_bar=True, rank_zero_only=True)    
        self.test_step_niqe.clear()  # free memory

        lpips3 = torch.stack(self.test_step_lpips3)
        lpips3 = torch.mean(lpips3)
        self.log('test/lpips3', lpips3, prog_bar=True, rank_zero_only=True)    
        self.test_step_lpips3.clear()  # free memory

        lpips15 = torch.stack(self.test_step_lpips15)
        lpips15 = torch.mean(lpips15)
        self.log('test/lpips15', lpips15, prog_bar=True, rank_zero_only=True)    
        self.test_step_lpips15.clear()  # free memory

        self.save_img_sequence(
            f"it{self.global_step}",
            f"test/",
            '(\d+)\.png',
            save_format='mp4',
            fps=30
        )


    def warped_lpips(self, pcl_xyz,pcl_rgb,i,j): # jth nearest view
        
        W,H = self.dataset.img_wh
        bw,bh = self.dataset.img_wh_base

        # find relative camera distances
        ts = self.dataset.poses[...,-1] #[N,3]
        dist = ts.unsqueeze(0) - ts.unsqueeze(1) # [1,N,3]-[N,1,3]=[N,N,3]
        dist = dist ** 2
        dist = dist.sum(-1) ** 0.5

        # find dists for current view
        dists = dist[i] #[N,3]
        inds = torch.argsort(dists) # ascending distances
        view_j_idx = inds[j] # take jth nearest view

        warped_img, warped_mask = self.warp_pcl(pcl_xyz, pcl_rgb,view_j_idx,bh,bw)
        # view_j_mask = self.dataset.fg_masks[view_j_idx].reshape(1,H,W,1).to(self.device)
        # warped_img = view_j_mask * warped_img + (1.0-view_j_mask) * self.default_image_background # apply view j mask to warped img

        # render from view_j instead of taking from rays.
        full_batch = self.dataset.sample_rays(strategy='full',
                                            idx=view_j_idx,
                                            supersample=self.cfg.supersample)
        full_out = self(full_batch, supersample=self.cfg.supersample)
        gt_rgb = full_out['comp_rgb'].reshape(1,H,W,3) #[1HWC]
        # gt_rgb = self.dataset.rays[view_j_idx].to(self.device).reshape(1,H,W,3)

        # visualize warped img
        # plt.figure(figsize=(20, 10))
        # plt.subplot(121)
        # plt.imshow(warped_img[0, ..., :3].cpu().numpy())
        # plt.subplot(122)
        # plt.imshow(gt_rgb[0, ..., :3].cpu().numpy())
        # plt.show()
        # assert False

        # downscale both images to base dimensions
        warped_img = F.interpolate(warped_img.movedim(-1,1),size=(bh,bw),mode='bilinear',align_corners=False).movedim(1,-1)
        gt_rgb = F.interpolate(gt_rgb.movedim(-1,1),size=(bh,bw),mode='bilinear',align_corners=False).movedim(1,-1)
        
        gt_rgb = warped_mask * gt_rgb + (1.0-warped_mask) * self.default_image_background

        # compute lpips
         # closer to "traditional" perceptual loss, when used for optimization
        warped_img = warped_img *2.0 - 1.0
        warped_img = warped_img.movedim(-1,1)
        gt_rgb = gt_rgb *2.0 - 1.0
        gt_rgb = gt_rgb.movedim(-1,1)
        lpips_j = self.loss_fn_lpips(warped_img, gt_rgb)

        # print(f"raw lpips: {lpips_j}")
        # # rescale lpips by ratio of warped mask
        # print(warped_mask.shape)
        # masked_area = warped_mask[...,0].sum()
        # print(f"masked_area: {masked_area}")
        # rescale = (H*W)/masked_area
        # lpips_j *= rescale
        # print(f"rescaled lpips: {lpips_j}")

        return lpips_j
    
    def warp_pcl(self,pcl_xyz,pcl_rgb,idx,H,W):

        with torch.autocast(device_type="cuda",dtype=torch.float32):
            
            # project pcl to pytorch3d NDC space
            pcl_xyz = self.dataset.mvp_projection(pcl_xyz,idx)
            pcl_rgb = pcl_rgb.clamp(0,1)

            # scale coordinates by aspect ratio (for non-square images)
            if W>H:
                aspect_ratio = W/H
                pcl_xyz[:,0] *= aspect_ratio
            else:
                aspect_ratio = H/W
                pcl_xyz[:,1] *= aspect_ratio

            # filter outliers
            outlier_mask = pcl_xyz[:,-1]>0.1
            pcl_xyz = pcl_xyz[outlier_mask]
            pcl_rgb = pcl_rgb[outlier_mask]

            points_proj = Pointclouds([pcl_xyz],features=[pcl_rgb])

            # visualize NDC pcl
            # fig = plot_scene(
            #     {
            #         "Pointcloud": {
            #             "scene": points_proj,
            #         }
            #     },
            #     xaxis={"backgroundcolor":"rgb(200, 200, 230)"},
            #     yaxis={"backgroundcolor":"rgb(230, 200, 200)"},
            #     zaxis={"backgroundcolor":"rgb(200, 230, 200)"}, 
            #     axis_args=AxisArgs(showgrid=True),
            # )
            # fig.show()

            # rasterization
            raster_settings = PointsRasterizationSettings(
                image_size=(H,W), 
                radius = 0.003,
                points_per_pixel = 10,
                bin_size=0
            )

            idx, zbuf, dists2 = rasterize_points(
                points_proj,
                image_size=raster_settings.image_size,
                radius=raster_settings.radius,
                points_per_pixel=raster_settings.points_per_pixel,
                bin_size=raster_settings.bin_size,
                max_points_per_bin=raster_settings.max_points_per_bin,
            )
            fragments=PointFragments(idx=idx, zbuf=zbuf, dists=dists2)

            compositor=AlphaCompositor()

            # rendering
            r = raster_settings.radius
            dists2 = fragments.dists.permute(0, 3, 1, 2)
            weights = 1 - dists2 / (r * r)
            images = compositor(
                fragments.idx.long().permute(0, 3, 1, 2),
                weights,
                points_proj.features_packed().permute(1, 0),
            )
            warped_img = images.permute(0, 2, 3, 1) #1,H,W,3

            # render warped mask
            points_proj = Pointclouds([pcl_xyz],features=[torch.ones_like(pcl_rgb)])

            idx, zbuf, dists2 = rasterize_points(
                points_proj,
                image_size=raster_settings.image_size,
                radius=raster_settings.radius,
                points_per_pixel=raster_settings.points_per_pixel,
                bin_size=raster_settings.bin_size,
                max_points_per_bin=raster_settings.max_points_per_bin,
            )
            fragments=PointFragments(idx=idx, zbuf=zbuf, dists=dists2)

            # rendering
            r = raster_settings.radius
            dists2 = fragments.dists.permute(0, 3, 1, 2)
            weights = 1 - dists2 / (r * r)
            images = compositor(
                fragments.idx.long().permute(0, 3, 1, 2),
                weights,
                points_proj.features_packed().permute(1, 0),
            )
            warped_mask = images.permute(0, 2, 3, 1) #1,H,W,1

            return warped_img, warped_mask