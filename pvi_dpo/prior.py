# Adapted from DiffuEraser (https://github.com/lixiaowen-xw/DiffuEraser, Apache-2.0),
# which wraps ProPainter (https://github.com/sczhou/ProPainter, NTU S-Lab License 1.0).
# Changes: frames and masks are passed in memory instead of through video files, and the
# prior is returned as arrays (no lossy re-encoding). The propagation logic is unchanged.
"""ProPainter prior: a fast propagation-based first guess that PVI-DPO refines."""

from __future__ import annotations

import gc
import os
from typing import List

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .propainter.model.modules.flow_comp_raft import RAFT_bi
from .propainter.model.propainter import InpaintGenerator
from .propainter.model.recurrent_flow_completion import RecurrentFlowCompleteNet

MAX_SIDE = 960


def _to_tensors(images: List[Image.Image]) -> torch.Tensor:
    arr = np.stack([np.asarray(im) for im in images], axis=0)  # T,H,W[,C]
    if arr.ndim == 3:
        arr = arr[..., None]
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(255.0)  # T,C,H,W


def _get_ref_index(mid_neighbor_id, neighbor_ids, length, ref_stride=10, ref_num=-1):
    ref_index = []
    if ref_num == -1:
        for i in range(0, length, ref_stride):
            if i not in neighbor_ids:
                ref_index.append(i)
    else:
        start_idx = max(0, mid_neighbor_id - ref_stride * (ref_num // 2))
        end_idx = min(length, mid_neighbor_id + ref_stride * (ref_num // 2))
        for i in range(start_idx, end_idx, ref_stride):
            if i not in neighbor_ids:
                if len(ref_index) > ref_num:
                    break
                ref_index.append(i)
    return ref_index


class ProPainterPrior:
    def __init__(self, model_dir: str, device):
        self.device = torch.device(device)
        self.fix_raft = RAFT_bi(os.path.join(model_dir, "raft-things.pth"), self.device)
        self.fix_flow_complete = RecurrentFlowCompleteNet(os.path.join(model_dir, "recurrent_flow_completion.pth"))
        for p in self.fix_flow_complete.parameters():
            p.requires_grad = False
        self.fix_flow_complete.to(self.device).eval()
        self.model = InpaintGenerator(model_path=os.path.join(model_dir, "ProPainter.pth")).to(self.device).eval()

    def _raft(self, frames, raft_iter, short_clip_len):
        length = frames.size(1)
        if length > short_clip_len:
            fwd, bwd = [], []
            for f in range(0, length, short_clip_len):
                end_f = min(length, f + short_clip_len)
                clip = frames[:, f:end_f] if f == 0 else frames[:, f - 1:end_f]
                flows_f, flows_b = self.fix_raft(clip, iters=raft_iter)
                fwd.append(flows_f)
                bwd.append(flows_b)
                torch.cuda.empty_cache()
            return torch.cat(fwd, dim=1), torch.cat(bwd, dim=1)
        flows = self.fix_raft(frames, iters=raft_iter)
        torch.cuda.empty_cache()
        return flows

    def _complete_flow(self, gt_flows_bi, flow_masks, subvideo_length):
        flow_length = gt_flows_bi[0].size(1)
        if flow_length > subvideo_length:
            pred_f, pred_b = [], []
            pad_len = 5
            for f in range(0, flow_length, subvideo_length):
                s_f = max(0, f - pad_len)
                e_f = min(flow_length, f + subvideo_length + pad_len)
                pad_len_s = max(0, f) - s_f
                pad_len_e = e_f - min(flow_length, f + subvideo_length)
                sub = (gt_flows_bi[0][:, s_f:e_f], gt_flows_bi[1][:, s_f:e_f])
                pred_sub, _ = self.fix_flow_complete.forward_bidirect_flow(sub, flow_masks[:, s_f:e_f + 1])
                pred_sub = self.fix_flow_complete.combine_flow(sub, pred_sub, flow_masks[:, s_f:e_f + 1])
                pred_f.append(pred_sub[0][:, pad_len_s:e_f - s_f - pad_len_e])
                pred_b.append(pred_sub[1][:, pad_len_s:e_f - s_f - pad_len_e])
                torch.cuda.empty_cache()
            return torch.cat(pred_f, dim=1), torch.cat(pred_b, dim=1)
        pred, _ = self.fix_flow_complete.forward_bidirect_flow(gt_flows_bi, flow_masks)
        pred = self.fix_flow_complete.combine_flow(gt_flows_bi, pred, flow_masks)
        torch.cuda.empty_cache()
        return pred

    def _img_propagation(self, frames, masks_dilated, pred_flows_bi, prop_len, h, w):
        masked_frames = frames * (1 - masks_dilated)
        length = frames.size(1)
        if length > prop_len:
            upd_frames, upd_masks = [], []
            pad_len = 10
            for f in range(0, length, prop_len):
                s_f = max(0, f - pad_len)
                e_f = min(length, f + prop_len + pad_len)
                pad_len_s = max(0, f) - s_f
                pad_len_e = e_f - min(length, f + prop_len)
                b, t, _, _, _ = masks_dilated[:, s_f:e_f].size()
                flows_sub = (pred_flows_bi[0][:, s_f:e_f - 1], pred_flows_bi[1][:, s_f:e_f - 1])
                prop_imgs, upd_local = self.model.img_propagation(
                    masked_frames[:, s_f:e_f], flows_sub, masks_dilated[:, s_f:e_f], "nearest")
                upd = frames[:, s_f:e_f] * (1 - masks_dilated[:, s_f:e_f]) + \
                    prop_imgs.view(b, t, 3, h, w) * masks_dilated[:, s_f:e_f]
                upd_frames.append(upd[:, pad_len_s:e_f - s_f - pad_len_e])
                upd_masks.append(upd_local.view(b, t, 1, h, w)[:, pad_len_s:e_f - s_f - pad_len_e])
                torch.cuda.empty_cache()
            return torch.cat(upd_frames, dim=1), torch.cat(upd_masks, dim=1)
        b, t, _, _, _ = masks_dilated.size()
        prop_imgs, upd_local = self.model.img_propagation(masked_frames, pred_flows_bi, masks_dilated, "nearest")
        upd = frames * (1 - masks_dilated) + prop_imgs.view(b, t, 3, h, w) * masks_dilated
        torch.cuda.empty_cache()
        return upd, upd_local.view(b, t, 1, h, w)

    @torch.no_grad()
    def __call__(self, frames: List[np.ndarray], masks: List[np.ndarray], ref_stride: int = 10,
                 neighbor_length: int = 10, subvideo_length: int = 50, raft_iter: int = 20,
                 fp16: bool = True, progress: bool = True) -> List[np.ndarray]:
        """Return prior frames (uint8 RGB) at the size of ``frames``.

        ``masks`` are binary arrays (1 = hole) that are already dilated as desired.
        """
        out_h, out_w = frames[0].shape[:2]
        use_half = fp16 and self.device.type != "cpu"

        size = (out_w, out_h)
        if max(size) > MAX_SIDE:
            scale = MAX_SIDE / max(size)
            size = (int(scale * out_w), int(scale * out_h))
        size = (size[0] - size[0] % 8, size[1] - size[1] % 8)
        w, h = size

        pil_frames = [Image.fromarray(f) for f in frames]
        if pil_frames[0].size != size:
            pil_frames = [f.resize(size) for f in pil_frames]
        pil_masks = [Image.fromarray((m > 0).astype(np.uint8) * 255) for m in masks]
        if pil_masks[0].size != size:
            pil_masks = [m.resize(size, Image.NEAREST) for m in pil_masks]

        ori_frames_inp = [np.array(f).astype(np.uint8) for f in pil_frames]
        frames_t = (_to_tensors(pil_frames).unsqueeze(0) * 2 - 1).to(self.device)
        masks_bin = (_to_tensors(pil_masks) > 0.1).float().unsqueeze(0).to(self.device)
        flow_masks = masks_bin.clone()
        masks_dilated = masks_bin.clone()

        video_length = frames_t.size(1)
        longer = max(frames_t.size(-1), frames_t.size(-2))
        short_clip_len = 12 if longer <= 640 else 8 if longer <= 720 else 4 if longer <= 1280 else 2

        # flow (RAFT in fp32)
        gt_flows_bi = self._raft(frames_t, raft_iter, short_clip_len)
        gc.collect()

        if use_half:
            frames_t, flow_masks, masks_dilated = frames_t.half(), flow_masks.half(), masks_dilated.half()
            gt_flows_bi = (gt_flows_bi[0].half(), gt_flows_bi[1].half())
            self.fix_flow_complete = self.fix_flow_complete.half()
            self.model = self.model.half()
        else:
            self.fix_flow_complete = self.fix_flow_complete.float()
            self.model = self.model.float()

        pred_flows_bi = self._complete_flow(gt_flows_bi, flow_masks, subvideo_length)
        gc.collect()
        masks_dilated_ori = masks_dilated.clone()

        # pre-propagation on sampled frames for long videos
        prop_len = min(100, subvideo_length)
        if video_length > prop_len:
            sample_rate = video_length // (prop_len // 2)
            index_sample = list(range(0, video_length, sample_rate))
            s_frames = torch.stack([frames_t[0][i].to(torch.float32) for i in index_sample]).unsqueeze(0)
            s_masks = torch.stack([masks_dilated[0][i] for i in index_sample]).unsqueeze(0)
            s_flow_masks = torch.stack([flow_masks[0][i] for i in index_sample]).unsqueeze(0)
            s_gt_flows = self._raft(s_frames, raft_iter, short_clip_len)
            if use_half:
                s_frames, s_flow_masks, s_masks = s_frames.half(), s_flow_masks.half(), s_masks.half()
                s_gt_flows = (s_gt_flows[0].half(), s_gt_flows[1].half())
            s_pred_flows = self._complete_flow(s_gt_flows, s_flow_masks, subvideo_length)
            upd_frames, upd_masks = self._img_propagation(s_frames, s_masks, s_pred_flows, prop_len, h, w)
            for i, index in enumerate(index_sample):
                frames_t[0][index] = upd_frames[0][i]
                masks_dilated[0][index] = upd_masks[0][i]

        # frame-by-frame image propagation
        updated_frames, updated_masks = self._img_propagation(frames_t, masks_dilated, pred_flows_bi, prop_len, h, w)

        # feature propagation + transformer
        comp_frames = [None] * video_length
        neighbor_stride = neighbor_length // 2
        ref_num = subvideo_length // ref_stride if video_length > subvideo_length else -1
        iterator = range(0, video_length, neighbor_stride)
        for f in tqdm(iterator, desc="ProPainter prior", disable=not progress):
            neighbor_ids = list(range(max(0, f - neighbor_stride), min(video_length, f + neighbor_stride + 1)))
            ref_ids = _get_ref_index(f, neighbor_ids, video_length, ref_stride, ref_num)
            sel = neighbor_ids + ref_ids
            sel_flows = (pred_flows_bi[0][:, neighbor_ids[:-1]], pred_flows_bi[1][:, neighbor_ids[:-1]])
            pred_img = self.model(updated_frames[:, sel], sel_flows, masks_dilated[:, sel],
                                  updated_masks[:, sel], len(neighbor_ids))
            pred_img = pred_img.view(-1, 3, h, w)
            pred_img = ((pred_img + 1) / 2).float().cpu().permute(0, 2, 3, 1).numpy() * 255
            binary = masks_dilated_ori[0, neighbor_ids].float().cpu().permute(0, 2, 3, 1).numpy().astype(np.uint8)
            for i, idx in enumerate(neighbor_ids):
                img = np.array(pred_img[i]).astype(np.uint8) * binary[i] + ori_frames_inp[idx] * (1 - binary[i])
                if comp_frames[idx] is None:
                    comp_frames[idx] = img
                else:
                    comp_frames[idx] = comp_frames[idx].astype(np.float32) * 0.5 + img.astype(np.float32) * 0.5
                comp_frames[idx] = comp_frames[idx].astype(np.uint8)
            torch.cuda.empty_cache()

        if (w, h) != (out_w, out_h):
            comp_frames = [cv2.resize(f, (out_w, out_h)) for f in comp_frames]
        return comp_frames
