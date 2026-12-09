import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
import time

from functools import lru_cache, wraps

warnings.filterwarnings("ignore", category=UserWarning)

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch
from kornia.feature import LoFTR as LoFTR_kornia
import kornia as K
import kornia.feature as KF

def timer(func):

    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        print(f"{func.__name__}{elapsed_time:.6f}")
        return result
    return wrapper

IMAGE_EXTENSIONS = ('.png', '.jpg')

# @timer
def calculate_density(points):
    if len(points) <= 2:
        return 0
        
    points = np.array(points)
    x_min, y_min = np.min(points, axis=0)
    x_max, y_max = np.max(points, axis=0)
    area = max(1, (x_max - x_min) * (y_max - y_min))
    return len(points) / area

def read_images_text(path_to_images_txt):
    images = {}
    
    with open(path_to_images_txt, "r") as fid:
        lines = fid.readlines()

        i = 0
        while i < len(lines):
            if lines[i].startswith("#"):
                i += 1
                continue
                
            data = lines[i].strip().split()
            image_id = int(data[0])
            qw, qx, qy, qz = map(float, data[1:5])
            tx, ty, tz = map(float, data[5:8])
            camera_id = int(data[8])
            name = data[9]
            
            images[image_id] = {
                "rotation": [qw, qx, qy, qz],
                "translation": [tx, ty, tz],
                "camera_id": camera_id,
                "name": name
            }
            
            i += 2
    
    return images

def calculate_distance(cam1_pos, cam2_pos):
    return np.linalg.norm(np.array(cam1_pos) - np.array(cam2_pos))

def qvec2rotmat(qvec):
    return np.array([
        [1 - 2 * qvec[2]**2 - 2 * qvec[3]**2,
         2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
         2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2]],
        [2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
         1 - 2 * qvec[1]**2 - 2 * qvec[3]**2,
         2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1]],
        [2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
         2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
         1 - 2 * qvec[1]**2 - 2 * qvec[2]**2]])

def get_camera_center(qvec, tvec):
    R = qvec2rotmat(qvec)
    return -R.T @ tvec

def find_nearby_cameras(images, target_camera_id, distance_threshold, use_camera_center=True, debug=False):
    if target_camera_id not in images:
        return []
    target_data = images[target_camera_id]
    
    qvec_key = None
    tvec_key = None
    name_key = None
    
    for key in ["qvec", "quaternion", "rotation", "quat"]:
        if key in target_data:
            qvec_key = key
            break
    
    for key in ["translation", "tvec", "position", "trans"]:
        if key in target_data:
            tvec_key = key
            break
    
    for key in ["name", "filename", "image_name", "path"]:
        if key in target_data:
            name_key = key
            break
    
    if debug:
        print(f"Available keys in image data: {list(target_data.keys())}")
        print(f"Using qvec_key: {qvec_key}, tvec_key: {tvec_key}, name_key: {name_key}")
    
    if tvec_key is None:
        raise KeyError(f"Translation key not found. Available keys: {list(target_data.keys())}")
    
    if use_camera_center and qvec_key is not None:
        target_pos = get_camera_center(
            np.array(target_data[qvec_key]), 
            np.array(target_data[tvec_key])
        )
    else:
        target_pos = np.array(target_data[tvec_key])
        use_camera_center = False
    
    nearby_cameras = []
    
    for cam_id, cam_data in images.items():
        if cam_id == target_camera_id:
            continue
            
        if use_camera_center and qvec_key is not None:
            cam_pos = get_camera_center(
                np.array(cam_data[qvec_key]), 
                np.array(cam_data[tvec_key])
            )
        else:
            cam_pos = np.array(cam_data[tvec_key])
        
        distance = np.linalg.norm(target_pos - cam_pos)
        
        if distance <= distance_threshold:
            cam_name = cam_data.get(name_key, f"Camera_{cam_id}") if name_key else f"Camera_{cam_id}"
            nearby_cameras.append({
                "camera_id": cam_id,
                "name": cam_name,
                "distance": distance
            })
    
    nearby_cameras.sort(key=lambda x: x["distance"])

    return nearby_cameras

class PatchMatcherLoFTR:
    def __init__(self, id, colmap_output_path=None, colmap_images_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.matcher = LoFTR_kornia(pretrained='outdoor').eval().to(self.device)
        
        self.colmap_images_path = colmap_images_path
        self.image_path_map = self._create_image_path_map()
        self.images = None
        if colmap_output_path:
            images_txt_path = os.path.join(colmap_output_path, "images.txt")
            if os.path.exists(images_txt_path):
                self.images = read_images_text(images_txt_path)
        
        self.id = None
        if self.images:
            target_basename = os.path.splitext(id)[0]
            for index, image_data in self.images.items():
                if os.path.splitext(image_data['name'])[0] == target_basename:
                    self.id = index
                    break
            if self.id is None:
                raise ValueError(f"'{id}' not found in images.txt.")

        self.nearby_cameras_cache = {}

    @lru_cache(maxsize=1)
    def _create_image_path_map(self):
        path_map = {}
        if self.colmap_images_path and os.path.isdir(self.colmap_images_path):
            for filename in os.listdir(self.colmap_images_path):
                if filename.lower().endswith(IMAGE_EXTENSIONS):
                    basename = os.path.splitext(filename)[0]
                    path_map[basename] = os.path.join(self.colmap_images_path, filename)
        return path_map

    def _preprocess_image(self, image):
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Normalize to [0, 1]
        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0
        
        return image

    def find_similar_patches(self, input_patch, source_image_paths, min_matches, max_similar_patches, patch_size):
        if not source_image_paths:
            return []

        if isinstance(input_patch, str):
            patch_img = cv2.imread(input_patch)
            patch_img = cv2.cvtColor(patch_img, cv2.COLOR_BGR2RGB)
        else:
            if input_patch.dtype != np.uint8:
                patch_img = (input_patch[:,:,:3] * 255).astype(np.uint8)
            else:
                patch_img = input_patch

        patch_gray = self._preprocess_image(patch_img)
        patch_tensor = torch.from_numpy(patch_gray)[None, None].to(self.device)
        
        verified_patches_info = []
        
        for source_path in source_image_paths:
            try:
                source_img = cv2.imread(source_path)
                source_img = cv2.cvtColor(source_img, cv2.COLOR_BGR2RGB)
                source_gray = self._preprocess_image(source_img)
                source_tensor = torch.from_numpy(source_gray)[None, None].to(self.device)
                
                with torch.no_grad():
                    correspondences = self.matcher({
                        'image0': patch_tensor,
                        'image1': source_tensor
                    })
                
                mkpts0 = correspondences['keypoints0'].cpu().numpy()
                mkpts1 = correspondences['keypoints1'].cpu().numpy()
                confidence = correspondences['confidence'].cpu().numpy()
                
                conf_mask = confidence > 0.3
                mkpts0 = mkpts0[conf_mask]
                mkpts1 = mkpts1[conf_mask]
                confidence = confidence[conf_mask]
                
                
                if len(mkpts0) < min_matches:
                    continue
                
                M, inliers = cv2.estimateAffinePartial2D(
                    mkpts0, mkpts1,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=5.0,
                    maxIters=10000,
                    confidence=0.95
                )
                
                if M is None or inliers is None:
                    continue
                
                inlier_count = np.sum(inliers)
                inlier_ratio = inlier_count / len(mkpts0)
                
                if inlier_count < 10: 
                    continue
                
                inlier_pts0 = mkpts0[inliers.ravel() == 1]
                inlier_pts1 = mkpts1[inliers.ravel() == 1]

                
                scale_factor = np.sqrt(M[0, 0]**2 + M[1, 0]**2)
                if scale_factor <= 1.0:
                    continue
            
            
                center_x, center_y = np.mean(inlier_pts1, axis=0)
                
                crop_size_w = patch_size[0]
                crop_size_h = patch_size[1]
                
                s_x_min = int(center_x - crop_size_w / 2)
                s_y_min = int(center_y - crop_size_h / 2)
                s_x_max = s_x_min + crop_size_w
                s_y_max = s_y_min + crop_size_h
                source_patch = source_img[s_y_min:s_y_max, s_x_min:s_x_max]
                if source_patch.shape[0] != crop_size_h or source_patch.shape[1] != crop_size_w:
                    continue
                avg_confidence = np.mean(confidence[inliers.ravel() == 1])
                
                patch_info = {
                    'source_path': source_path,
                    'source_region': (s_x_min, s_y_min, s_x_max, s_y_max),
                    'match_count': len(mkpts0),
                    'match_quality': inlier_ratio,
                    'source_patch': source_patch,
                    'scale_factor': scale_factor,
                    'avg_confidence': avg_confidence
                }
                verified_patches_info.append(patch_info)
                
            except Exception as e:
                print(f"Error processing {source_path}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        if not verified_patches_info:
            return []
        
        verified_patches_info.sort(key=lambda x: x['scale_factor'], reverse=True)
        return verified_patches_info[:max_similar_patches]

    def find_nearby_images(self, target_camera_id, distance_threshold):
        cache_key = f"{target_camera_id}_{distance_threshold}"
        if cache_key not in self.nearby_cameras_cache:
            nearby_cameras = find_nearby_cameras(self.images, target_camera_id, distance_threshold)
            self.nearby_cameras_cache[cache_key] = [
                self.image_path_map[os.path.splitext(cam['name'])[0]] 
                for cam in nearby_cameras 
                if os.path.splitext(cam['name'])[0] in self.image_path_map
            ]
        return self.nearby_cameras_cache[cache_key]



_patch_matcher_instance = None

def get_patch_matcher(id, colmap_output_path, colmap_images_path):
    global _patch_matcher_instance
    if _patch_matcher_instance is None:
        _patch_matcher_instance = PatchMatcherLoFTR(id, colmap_output_path, colmap_images_path)
    return _patch_matcher_instance

def find_similar_patches_with_distance_example(input_patch, id, sparse_txt, images_path, patch_size, full_size, top_n=5):
    patch_matcher = get_patch_matcher(id, sparse_txt, images_path)
    nearby_image_paths = patch_matcher.find_nearby_images(patch_matcher.id, distance_threshold=5)

    if not nearby_image_paths:
        print("No nearby images found.")
        return []

    similar_patches = patch_matcher.find_similar_patches(
        input_patch,
        source_image_paths=nearby_image_paths,
        min_matches=5,
        max_similar_patches=5,
        patch_size=patch_size
    )

    candidate_list = []
    if similar_patches:
        for match in similar_patches[:top_n]:
            x_min, y_min, _, _ = match['source_region']
            source_region = match['source_region']
            if not (0 <= source_region[0] and
                    0 <= source_region[1] and
                    0 < source_region[2] <= full_size[0] and
                    0 < source_region[3] <= full_size[1] and
                    source_region[0] < source_region[2] and
                    source_region[1] < source_region[3]):
                continue
            
            candidate_list.append({
                'patch': match['source_patch'],
                'image_name': os.path.basename(match['source_path']),
                'image_path': match['source_path'],
                'position': (y_min, x_min),
                'region': match['source_region'],
                'scale_factor': match.get('scale_factor', 1.0),
                'match_quality': match['match_quality']
            })
    try:
        return candidate_list[0]
    except:
        return None
        