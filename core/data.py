import h5py
import numpy as np
import cv2
import torch
import torch.utils.data as data
from utils import np_skew_symmetric
from eval_batching import collate_eval_samples


def collate_fn(batch):
    count = min(sample["xs"].shape[1] for sample in batch)
    fields = {"K1s": "K1", "K2s": "K2", "Rs": "R", "ts": "t",
              "T1s": "T1", "T2s": "T2", "virtPts": "virtPt"}
    data = {key: [sample[field] for sample in batch] for key, field in fields.items()}
    data["xs"], data["ys"] = [], []
    for sample in batch:
        xs, ys = sample["xs"], sample["ys"]
        if xs.shape[1] > count:
            indices = np.random.choice(xs.shape[1], count, replace=False)
            xs, ys = xs[:, indices, :], ys[indices, :]
        data["xs"].append(xs)
        data["ys"].append(ys)
    return {key: torch.from_numpy(np.stack(values)).float() for key, values in data.items()}


def collate_eval_fn(batch):
    return collate_eval_samples(batch, collate_fn)



class CorrespondencesDataset(data.Dataset):
    def __init__(self, filename, config):
        self.config = config
        self.filename = filename
        self.data = None
    def correctMatches(self, e_gt):
        # Project a 20 x 20 grid onto the epipolar constraint.
        axis = np.arange(-1, 1, 0.1)
        xx, yy = np.meshgrid(axis, axis)
        grid = np.stack((xx, yy), axis=-1).astype(np.float32).reshape(1, -1, 2)
        pts1_virt_b, pts2_virt_b = cv2.correctMatches(e_gt.reshape(3, 3), grid, grid.copy())
        return pts1_virt_b.squeeze(), pts2_virt_b.squeeze()

    def norm_input(self, x):
        x_mean = np.mean(x, axis=0)
        dist = x - x_mean
        meandist = np.sqrt((dist**2).sum(axis=1)).mean()
        scale = np.sqrt(2) / meandist
        T = np.zeros([3,3])
        T[0,0], T[1,1], T[2,2] = scale, scale, 1
        T[0,2], T[1,2] = -scale*x_mean[0], -scale*x_mean[1]
        x = x * np.asarray([T[0,0], T[1,1]]) + np.array([T[0,2], T[1,2]])
        return x, T
    
    def __getitem__(self, index):
        if self.data is None:
            self.data = h5py.File(self.filename,'r')

        data_key = str(index)
        xs = np.asarray(self.data['xs'][data_key])
        ys = np.asarray(self.data['ys'][data_key])
        R = np.asarray(self.data['Rs'][data_key])
        t = np.asarray(self.data['ts'][data_key])
        if self.config.use_ratio or self.config.use_mutual:
            mask = np.ones(xs.shape[1], dtype=bool)
            if self.config.use_ratio:
                ratios = np.asarray(self.data['ratios'][data_key]).reshape(-1)
                mask &= ratios < self.config.ratio_test_th
            if self.config.use_mutual:
                mask &= np.asarray(self.data['mutuals'][data_key]).reshape(-1).astype(bool)
            xs, ys = xs[:, mask, :], ys[mask, :]

        e_gt_unnorm = np.reshape(np.matmul(
            np.reshape(np_skew_symmetric(t.astype('float64').reshape(1,3)), (3, 3)), np.reshape(R.astype('float64'), (3, 3))), (3, 3))
        e_gt = e_gt_unnorm / np.linalg.norm(e_gt_unnorm)
        
        if self.config.use_fundamental:
            cx1 = np.asarray(self.data['cx1s'][data_key])
            cy1 = np.asarray(self.data['cy1s'][data_key])
            cx2 = np.asarray(self.data['cx2s'][data_key])
            cy2 = np.asarray(self.data['cy2s'][data_key])
            f1 = np.asarray(self.data['f1s'][data_key])
            f2 = np.asarray(self.data['f2s'][data_key])
            f1 = f1[0] if f1.ndim == 2 else f1
            f2 = f2[0] if f2.ndim == 2 else f2

            K1 = np.asarray([
                [f1[0], 0, cx1[0]],
                [0, f1[1], cy1[0]],
                [0, 0, 1]
                ])
            K2 = np.asarray([
                [f2[0], 0, cx2[0]],
                [0, f2[1], cy2[0]],
                [0, 0, 1]
                ])
            x1, x2 = xs[0,:,:2], xs[0,:,2:4]
            x1 = x1 * np.asarray([K1[0,0], K1[1,1]]) + np.array([K1[0,2], K1[1,2]])
            x2 = x2 * np.asarray([K2[0,0], K2[1,1]]) + np.array([K2[0,2], K2[1,2]])
            # norm input
            x1, T1 = self.norm_input(x1)
            x2, T2 = self.norm_input(x2)
            
            xs = np.concatenate([x1,x2],axis=-1).reshape(1,-1,4)
            # get F
            e_gt = np.matmul(np.matmul(np.linalg.inv(K2).T, e_gt), np.linalg.inv(K1))
            # get F after norm
            e_gt_unnorm = np.matmul(np.matmul(np.linalg.inv(T2).T, e_gt), np.linalg.inv(T1))
            e_gt = e_gt_unnorm / np.linalg.norm(e_gt_unnorm)
        else:
            K1, K2 = np.zeros(1), np.zeros(1)
            T1, T2 = np.zeros(1), np.zeros(1)

        pts1_virt, pts2_virt = self.correctMatches(e_gt)

        pts_virt = np.concatenate([pts1_virt, pts2_virt], axis=1).astype('float64')
        return {'K1':K1, 'K2':K2, 'R':R, 't':t, \
        'xs':xs, 'ys':ys, 'T1':T1, 'T2':T2, 'virtPt':pts_virt}
        
    def reset(self):
        if getattr(self, 'data', None) is not None:
            self.data.close()
        self.data = None

    def __len__(self):
        if self.data is None:
            self.data = h5py.File(self.filename,'r')
            _len = len(self.data['xs'])
            self.data.close()
            self.data = None
        else:
            _len = len(self.data['xs'])
        return _len

    def __del__(self):
        self.reset()
