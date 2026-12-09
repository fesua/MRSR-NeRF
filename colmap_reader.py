import numpy as np
import cv2
import os

class ColmapReader:
    """COLMAP sparse reconstruction reader"""
    def __init__(self, sparse_path):
        self.sparse_path = sparse_path
        self.cameras = self._read_cameras()
        self.images, self.image_name_map = self._read_images()
        
    def _read_cameras(self):
        cameras = {}
        with open(os.path.join(self.sparse_path, 'cameras.txt'), 'r') as f:
            for line in f:
                if line.startswith('#'):
                    continue
                parts = line.strip().split()
                if len(parts) > 0:
                    camera_id = int(parts[0])
                    model = parts[1]
                    width = int(parts[2])
                    height = int(parts[3])
                    params = list(map(float, parts[4:]))
                    cameras[camera_id] = {
                        'model': model,
                        'width': width,
                        'height': height,
                        'params': params
                    }
        return cameras
    
    def _read_images(self):
        images = {}
        image_name_map = {}
        
        with open(os.path.join(self.sparse_path, 'images.txt'), 'r') as f:
            lines = f.readlines()
            for i in range(0, len(lines), 2):
                if lines[i].startswith('#'):
                    continue
                parts = lines[i].strip().split()
                if len(parts) > 0:
                    image_id = int(parts[0])
                    qw, qx, qy, qz = map(float, parts[1:5])
                    tx, ty, tz = map(float, parts[5:8])
                    camera_id = int(parts[8])
                    name = parts[9]
                    
                    # Quaternion to rotation matrix
                    R = self._quat2mat([qw, qx, qy, qz])
                    t = np.array([tx, ty, tz])
                    
                    image_data = {
                        'image_id': image_id,
                        'R': R,
                        't': t,
                        'camera_id': camera_id
                    }
                    
                    images[name] = image_data
                    
                    name_without_ext = os.path.splitext(name)[0]
                    image_name_map[name_without_ext] = name
                    
        return images, image_name_map
    
    def _quat2mat(self, quat):
        """Convert quaternion to rotation matrix"""
        q = np.array(quat)
        n = np.dot(q, q)
        if n < np.finfo(float).eps:
            return np.eye(3)
        q *= np.sqrt(2.0 / n)
        q = np.outer(q, q)
        return np.array([
            [1.0-q[2,2]-q[3,3], q[1,2]-q[3,0], q[1,3]+q[2,0]],
            [q[1,2]+q[3,0], 1.0-q[1,1]-q[3,3], q[2,3]-q[1,0]],
            [q[1,3]-q[2,0], q[2,3]+q[1,0], 1.0-q[1,1]-q[2,2]]
        ])
    
    def _find_matching_image_name(self, query_name):
        if query_name in self.images:
            return query_name
        
        query_without_ext = os.path.splitext(query_name)[0]
        if query_without_ext in self.image_name_map:
            return self.image_name_map[query_without_ext]
        
        for stored_name in self.images.keys():
            stored_without_ext = os.path.splitext(stored_name)[0]
            if stored_without_ext == query_without_ext:
                return stored_name
        
        query_lower = query_without_ext.lower()
        for stored_name in self.images.keys():
            stored_without_ext = os.path.splitext(stored_name)[0]
            if stored_without_ext.lower() == query_lower:
                return stored_name
        
        available_names = list(self.images.keys())[:5]
        raise KeyError(f"Image '{query_name}' not found in COLMAP data. "
                      f"Available images (first 5): {available_names}")
    
    def get_camera_params(self, image_name):
        """Get camera intrinsic and extrinsic parameters"""
        matched_name = self._find_matching_image_name(image_name)
        img_info = self.images[matched_name]
        cam_info = self.cameras[img_info['camera_id']]
        
        # Parse intrinsics based on camera model
        if cam_info['model'] == 'SIMPLE_PINHOLE':
            f = cam_info['params'][0]
            cx = cam_info['params'][1]
            cy = cam_info['params'][2]
            K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
        elif cam_info['model'] == 'PINHOLE':
            fx = cam_info['params'][0]
            fy = cam_info['params'][1]
            cx = cam_info['params'][2]
            cy = cam_info['params'][3]
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        elif cam_info['model'] == 'SIMPLE_RADIAL':
            f = cam_info['params'][0]
            cx = cam_info['params'][1]
            cy = cam_info['params'][2]
            K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
        elif cam_info['model'] == 'RADIAL':
            f = cam_info['params'][0]
            cx = cam_info['params'][1]
            cy = cam_info['params'][2]
            K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
        else:
            print(f"Warning: Camera model {cam_info['model']} not fully supported, using simplified model")
            if len(cam_info['params']) >= 4:
                fx = cam_info['params'][0]
                fy = cam_info['params'][1] if cam_info['params'][1] != 0 else fx
                cx = cam_info['params'][2]
                cy = cam_info['params'][3]
                K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            else:
                f = cam_info['params'][0] if len(cam_info['params']) > 0 else cam_info['width'] / 2
                cx = cam_info['width'] / 2
                cy = cam_info['height'] / 2
                K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
        
        # Extrinsics
        R = img_info['R']
        t = img_info['t']
        
        return K, R, t, cam_info['width'], cam_info['height']

class ColmapReaderWithDepth(ColmapReader):
    """Extended ColmapReader with depth transformation capabilities"""
    
    def __init__(self, sparse_path, depth_dir=None):
        super().__init__(sparse_path)
        self.depth_dir = depth_dir
    
    def pixel_to_world(self, image_name, depth_map, pixel_coords=None):
        K, R, t, width, height = self.get_camera_params(image_name)
        actual_height, actual_width = depth_map.shape
        
        if (width != actual_width) or (height != actual_height):
            K = K.copy()
            K[0, 0] *= actual_width / width
            K[1, 1] *= actual_height / height
            K[0, 2] *= actual_width / width
            K[1, 2] *= actual_height / height
        
        C = -R.T @ t
        
        if pixel_coords is None:
            xx, yy = np.meshgrid(np.arange(actual_width), np.arange(actual_height))
            pixels = np.stack([xx, yy, np.ones_like(xx)], axis=-1)
            depths = depth_map
        else:
            pixels = np.concatenate([pixel_coords, np.ones((len(pixel_coords), 1))], axis=1)
            depths = depth_map[pixel_coords[:, 1], pixel_coords[:, 0]]
        
        K_inv = np.linalg.inv(K)
        
        if pixel_coords is None:
            rays_cam = np.reshape(pixels, (-1, 3)) @ K_inv.T
            rays_cam = np.reshape(rays_cam, (actual_height, actual_width, 3))
            
            rays_world = rays_cam @ R.T
            world_points = C[None, None, :] + rays_world * depths[:, :, None]
        else:
            rays_cam = pixels @ K_inv.T
            rays_world = rays_cam @ R.T
            world_points = C + rays_world * depths[:, None]
        
        return world_points
    
    def get_global_depth_z(self, image_name, depth_map):
        world_points = self.pixel_to_world(image_name, depth_map)
        return world_points[:, :, 2]
    
    def normalize_global_depth(self, depth_map):
        valid_depths = depth_map[np.isfinite(depth_map)]
        if len(valid_depths) == 0:
            return np.zeros_like(depth_map)

        p_min = np.percentile(valid_depths, 1)
        p_max = np.percentile(valid_depths, 99)
        
        if p_max == p_min:
            return np.zeros_like(depth_map)

        clipped_depth = np.clip(depth_map, p_min, p_max)
        normalized_depth = (clipped_depth - p_min) / (p_max - p_min)
        
        return normalized_depth
