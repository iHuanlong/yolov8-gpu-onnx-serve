import numpy as np
import cv2

def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    """
    YOLO 标准预处理：保持长宽比缩放 + 灰边填充到 new_shape
    和 ultralytics 原生 letterbox 行为一致，必须和 postprocess 的反推逻辑配对使用

    Args:
        img: 原图 BGR (H, W, 3)
        new_shape: 目标尺寸 (h, w)
        color: 灰边填充颜色，YOLO 默认 (114,114,114)
    Returns:
        img_out: letterbox 后的图 (new_shape[0], new_shape[1], 3)
        ratio: (rw, rh) 缩放比例（两值相等，因为保持长宽比）
        (pad_w, pad_h): 左/上 填充像素数
    """
    orig_h, orig_w = img.shape[:2]
    target_h, target_w = new_shape

    # 1. 取较小缩放比，保证整图都能塞进 target，长边对齐
    #    例：1920x1080 -> target 640x640
    #       rw = 640/1920 = 0.333, rh = 640/1080 = 0.593
    #       取 0.333，缩放后 640x360，短边方向有空白
    ratio = min(target_w / orig_w, target_h / orig_h)
    new_unpad_w = int(round(orig_w * ratio))
    new_unpad_h = int(round(orig_h * ratio))

    # 2. 先按比例缩放（不填充）
    img_resized = cv2.resize(img, (new_unpad_w, new_unpad_h),
                             interpolation=cv2.INTER_LINEAR)

    # 3. 计算上下/左右填充量（居中放置）
    pad_w = (target_w - new_unpad_w) / 2
    pad_h = (target_h - new_unpad_h) / 2

    # 4. cv2.copyMakeBorder 要求整型像素，把 0.5 像素差挪到一边
    top = int(round(pad_h - 0.1))
    bottom = int(round(pad_h + 0.1))
    left = int(round(pad_w - 0.1))
    right = int(round(pad_w + 0.1))

    img_out = cv2.copyMakeBorder(
        img_resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=color
    )

    # 5. 确保输出尺寸严格等于 target（resize 取整可能有 1px 误差）
    if img_out.shape[:2] != (target_h, target_w):
        img_out = cv2.resize(img_out, (target_w, target_h))

    return img_out, (ratio, ratio), (pad_w, pad_h)


def postprocess(outputs, orig_img_shape, conf_thres=0.25, iou_thres=0.45):
    """
    YOLOv8 后处理
    Args:
        outputs: TensorRT 输出, shape (1, 84, 8400)
        orig_img_shape: 原始图片 (H, W)
        conf_thres: 置信度阈值
        iou_thres: NMS IoU 阈值
    Returns:
        list[dict]: 每个检测框的信息
    """
    # 1. 转置为 (8400, 84)
    preds = np.transpose(outputs[0], (1, 0))  # (8400, 84)
    
    # 2. 提取 xywh + 类别分数
    boxes = preds[:, :4]          # (8400, 4)
    scores = preds[:, 4:]         # (8400, 80) COCO 80类
    
    # 3. 取每个框的最大类别分数和类别ID
    cls_scores = np.max(scores, axis=1)        # (8400,)
    cls_ids = np.argmax(scores, axis=1)        # (8400,)
    
    # 4. 按置信度过滤
    mask = cls_scores > conf_thres
    boxes = boxes[mask]
    cls_scores = cls_scores[mask]
    cls_ids = cls_ids[mask]
    
    if len(boxes) == 0:
        return []
    
    # 5. xywh -> xyxy（中心点+宽高 → 左上角+右下角）
    # 注意：这里的 xywh 是归一化到 640x640 的
    x_center, y_center, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = x_center - w / 2
    y1 = y_center - h / 2
    x2 = x_center + w / 2
    y2 = y_center + h / 2
    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
    
    # 6. 缩放回原始图片尺寸
    orig_h, orig_w = orig_img_shape
    gain = min(640 / orig_w, 640 / orig_h)  # letterbox 缩放比例
    pad_x = (640 - orig_w * gain) / 2       # 左右填充
    pad_y = (640 - orig_h * gain) / 2       # 上下填充
    
    boxes_xyxy[:, [0, 2]] = (boxes_xyxy[:, [0, 2]] - pad_x) / gain
    boxes_xyxy[:, [1, 3]] = (boxes_xyxy[:, [1, 3]] - pad_y) / gain
    
    # 7. 裁剪到图片边界
    boxes_xyxy[:, [0, 2]] = np.clip(boxes_xyxy[:, [0, 2]], 0, orig_w)
    boxes_xyxy[:, [1, 3]] = np.clip(boxes_xyxy[:, [1, 3]], 0, orig_h)
    
    # 8. NMS
    indices = cv2.dnn.NMSBoxes(
        boxes_xyxy.tolist(),
        cls_scores.tolist(),
        conf_thres,
        iou_thres
    )
    
    # 9. 组装结果
    results = []
    for i in indices.flatten():
        results.append({
            "box": [float(v) for v in boxes_xyxy[i]],
            "confidence": float(cls_scores[i]),
            "class_id": int(cls_ids[i])
        })
    
    return results