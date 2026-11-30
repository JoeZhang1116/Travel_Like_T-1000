"""
person_dl.py -- coarse person prior from a pretrained instance-segmentation net (torchvision Mask R-CNN).

Why: in the real footage the person walks straight at the camera and then stands at the fence, so the same
background pixels are covered in (almost) every frame. Pure background subtraction cannot tell "a person who
never leaves" from "background". The net gives a robust but coarse (28x28 upsampled) person mask; it is used
    1. to exclude the person when building the clean plate (dilated -> edges don't matter), and
    2. as a region-of-interest / trimap for the classical background subtraction (person_mask.py),
       which then gives the pixel-accurate silhouette (and respects the fence bars in front of the person).
"""
import numpy as np


class PersonDetector:
    def __init__(self, device=None, score_thresh=0.5):
        import torch
        import torchvision
        from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        w = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.model = maskrcnn_resnet50_fpn_v2(weights=w).eval().to(self.device)
        self.score_thresh = score_thresh
        self.person_id = w.meta["categories"].index("person")

    def __call__(self, frames_bgr, batch=4, prev_box=None):
        """frames_bgr: list of HxWx3 uint8. Returns list of float32 HxW soft masks (0..1) of the main person
        (highest score, ties broken by proximity to the previous frame's box), zeros if none."""
        torch = self.torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(frames_bgr), batch):
                ims = [torch.from_numpy(f[..., ::-1].copy()).permute(2, 0, 1).float().div(255).to(self.device)
                       for f in frames_bgr[i:i + batch]]
                with torch.autocast(self.device, enabled=self.device == "cuda"):
                    res = self.model(ims)
                for r, f in zip(res, frames_bgr[i:i + batch]):
                    keep = (r["labels"] == self.person_id) & (r["scores"] >= self.score_thresh)
                    if not keep.any():
                        out.append(np.zeros(f.shape[:2], np.float32))
                        continue
                    boxes = r["boxes"][keep].float().cpu().numpy()
                    scores = r["scores"][keep].float().cpu().numpy()
                    masks = r["masks"][keep, 0].float().cpu().numpy()
                    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                    cost = -scores - 0.5 * areas / areas.max()
                    if prev_box is not None:
                        c = (boxes[:, :2] + boxes[:, 2:]) / 2
                        pc = (prev_box[:2] + prev_box[2:]) / 2
                        cost += np.linalg.norm(c - pc, axis=1) / max(f.shape[:2])
                    k = int(np.argmin(cost))
                    prev_box = boxes[k]
                    out.append(masks[k].astype(np.float32))
        return out
