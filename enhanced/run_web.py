# -*- coding: utf-8 -*-
"""
提升要求：用"掌纹识别算命系统"的算法(与源代码 1.py 完全一致的 Gabor 预处理 + 轮廓分类)
在网络上获取的掌纹图片上运行，输出三条主线的算命结果。
由于 GUI 的"圈选 ROI"是鼠标交互的，此处按程序内一致的算法复现，并以归一化多边形模拟圈选区域。
"""
import os
import cv2
import numpy as np
from skimage import morphology


# ============ 以下函数与 1.py 完全一致 ============
def Low_pass_Gausian_process(img, D0):
    a = img.shape
    if len(a) == 3:
        rows, cols, channels = img.shape
    else:
        rows, cols = img.shape
    mask = np.zeros((rows, cols))
    Locx = np.array(list(range(cols)) * rows).reshape([rows, cols])
    Locy = np.transpose((np.array(list(range(rows)) * cols).reshape([cols, rows])))
    D = np.sqrt((Locx - cols / 2) ** 2 + (Locy - rows / 2) ** 2)
    mask = np.exp(-D ** 2 / D0 ** 2 / 2)
    f1 = np.fft.fft2(img)
    f1shift = np.fft.fftshift(f1)
    f1shift = f1shift * mask
    f2shift = np.fft.ifftshift(f1shift)
    img_new = np.fft.ifft2(f2shift)
    img_new = np.abs(img_new)
    return img_new


def gabor_wavelet(rows, cols, orientation, scale, n_orientation):
    kmax = np.pi / 2
    f = np.sqrt(2)
    delt2 = (2 * np.pi) ** 2
    k = (kmax / (f ** scale)) * np.exp(1j * orientation * np.pi / n_orientation / 2)
    kn2 = np.abs(k) ** 2
    gw = np.zeros((rows, cols), np.complex128)
    for m in range(int(-rows / 2) + 1, int(rows / 2) + 1):
        for n in range(int(-cols / 2) + 1, int(cols / 2) + 1):
            t1 = np.exp(-0.5 * kn2 * (m ** 2 + n ** 2) / delt2)
            t2 = np.exp(1j * (np.real(k) * m + np.imag(k) * n))
            t3 = np.exp(-0.5 * delt2)
            gw[int(m + rows / 2 - 1), int(n + cols / 2 - 1)] = (kn2 / delt2) * t1 * (t2 - t3)
    return gw


class gabor():
    def __init__(self, R, C, n_orientation, scale):
        self.R = R
        self.C = C
        self.n_orientarion = n_orientation
        self.scale = scale
        self.orientation = np.array([u * np.pi / n_orientation for u in range(1, n_orientation + 1)])
        self.gabor_filters_sets = [gabor_wavelet(R, C, u, scale, n_orientation) for u in range(1, n_orientation + 1)]

    def filtering(self, img):
        graphs = np.array([cv2.filter2D(img, -1, np.real(gw)) for gw in self.gabor_filters_sets])
        return graphs


def preprocess(img, R0=40, ksize=5):
    after = np.uint8(Low_pass_Gausian_process(img, R0))
    processed = cv2.Laplacian(after, -1, ksize=ksize)
    img = cv2.equalizeHist(img)
    return processed


def process(img):
    GA = gabor(10, 10, 6, 2)
    gabor_filters = GA.gabor_filters_sets
    img = preprocess(img)  # 预处理
    After_gabor = []
    for i, gw in enumerate(gabor_filters):
        element = cv2.filter2D(img, -1, np.real(gw))
        After_gabor.append(element)
    Two_value = []
    for i, line in enumerate(After_gabor):
        _, TW = cv2.threshold(line, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        kernel = np.ones((2, 2), np.uint8)
        TW = cv2.erode(TW, kernel)
        Two_value.append(TW)
    con = []
    for i in Two_value:
        conective = morphology.remove_small_objects(i > 0, min_size=40, connectivity=1)
        con.append(conective)
    line = (np.sum(con, axis=0) / len(con))
    return line


def make_roi(img_shape, pts_norm):
    """用归一化坐标(0-1)生成 ROI 多边形掩码，pts_norm: [(x,y),...]"""
    rows, cols = img_shape[:2]
    pts = np.array([[int(x * cols), int(y * rows)] for (x, y) in pts_norm], np.int32).reshape((-1, 1, 2))
    mask = np.zeros(img_shape[:2], np.uint8)
    mask = cv2.fillPoly(mask, [pts], 255)
    return mask


def classify_line(fig_bin, roi_pts_norm, line_type, W, H):
    """复现 1.py 中 shengmingxian/zhihuixian/ganqingxian 的轮廓分析与判定逻辑。
    fig_bin: 预处理后的二值主线图(uint8, 0-255)。"""
    mask = make_roi(fig_bin.shape, roi_pts_norm)
    roi = cv2.bitwise_and(mask, fig_bin)  # 等价于 ROI.png = bitwise_and(mask2, img)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    img1 = cv2.dilate(roi, kernel, iterations=1)
    ret, thresh = cv2.threshold(img1, 127, 255, 0)
    contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    n_contours = int(len(contours))
    areas = []
    total = 0
    cx_sum = 0
    for i in range(n_contours):
        area = cv2.contourArea(contours[i])
        areas.append(area)
        total += area
        M = cv2.moments(contours[i])
        if M['m00'] != 0:
            cx = int(M['m10'] / M['m00'])
            cx_sum += cx
    lines_out = []
    broken = n_contours > 5
    if line_type == 'shengming':  # 生命线
        if broken:
            lines_out.append('生命线出现断裂情况：生命轨迹不至于一味毫无生机，断裂处提示某个时期可能出现疾病。')
        if total > 300:
            lines_out.append('生命线相对较长，生命力旺盛，意志坚定，充满活力，健康长寿。')
        else:
            lines_out.append('生命线相对较短、较细，身体可能较虚弱、意志相对薄弱，性格胆小害羞、相对内向。')
    elif line_type == 'zhihui':  # 智慧线
        if broken:
            lines_out.append('智慧线断断续续：拖延、迟钝、难以决定，宿命论人生观。')
        if total > 1300:
            lines_out.append('智慧线很长：具有很强的科学和数学才能，智慧与逻辑思维发达。')
        elif total > 1100:
            lines_out.append('智慧线相对较长：头脑控制感情，不意气用事。')
        else:
            lines_out.append('智慧线相对较短：思维比较简单单纯，有实用主义倾向。')
    elif line_type == 'ganqing':  # 感情线
        if broken:
            lines_out.append('感情线断断续续：爱情方面的失意，小心谨慎的天性，不相信爱。')
        if total > 1800:
            lines_out.append('感情线很长：可能具有嫉妒倾向，需要控制伴侣。')
        elif total > 1200:
            lines_out.append('感情线相对较长。')
        else:
            lines_out.append('感情线瘦弱单薄、缺少分叉：脆弱和对爱情的冷漠。')
    diag = {'n_contours': n_contours, 'total_area': int(total), 'cx_sum': int(cx_sum), 'broken': broken}
    return lines_out, diag, thresh, mask


def run_one(image_path, out_dir, tag, rois, W=640, H=480):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(tag, 'ERROR cannot read image'); return None
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # 缩放到算法标定的 640x480 尺度，使判定阈值有意义
    gray = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA)
    equalize = cv2.equalizeHist(gray)
    fig = process(equalize)          # Gabor 预处理
    fig_bin = np.uint8(fig * 255)
    cv2.imwrite(os.path.join(out_dir, tag + '_gabor.png'), fig_bin)
    # 在原图上画出三条主线的 ROI 选区（生命线蓝、智慧线绿、感情线红）
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    colors = {'shengming': (255, 0, 0), 'zhihui': (0, 255, 0), 'ganqing': (0, 0, 255)}
    for ltype, pts in rois.items():
        pt = np.array([[int(x * W), int(y * H)] for (x, y) in pts], np.int32).reshape((-1, 1, 2))
        cv2.polylines(overlay, [pt], True, colors[ltype], 2)
        cv2.putText(overlay, ltype, (int(pts[0][0] * W), max(10, int(pts[0][1] * H) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[ltype], 1)
    cv2.imwrite(os.path.join(out_dir, tag + '_roi.png'), overlay)
    results = {}
    for ltype, pts in rois.items():
        txt, diag, thresh, mask = classify_line(fig_bin, pts, ltype, W, H)
        cv2.imwrite(os.path.join(out_dir, '%s_line_%s.png' % (tag, ltype)), thresh)
        results[ltype] = {'text': txt, 'diag': diag}
    return results


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(base, 'output')
    os.makedirs(out, exist_ok=True)
    # 归一化 ROI 多边形(0-1 坐标)。掌纹三条主线的解剖位置：
    # 生命线: 拇指根部向下环绕大鱼际; 智慧线: 掌心横贯; 感情线: 小指下方横向。
    rois = {
        'shengming': [(0.05, 0.30), (0.35, 0.30), (0.45, 0.55), (0.30, 0.85), (0.05, 0.80)],
        'zhihui':    [(0.15, 0.30), (0.85, 0.30), (0.85, 0.50), (0.15, 0.50)],
        'ganqing':   [(0.15, 0.12), (0.85, 0.12), (0.85, 0.28), (0.15, 0.28)],
    }
    imgs = {
        'webpalm4': os.path.join(base, 'webpalm4.jpg'),
        'webpalm2': os.path.join(base, 'webpalm2.png'),
    }
    for tag, p in imgs.items():
        print('===== %s =====' % tag)
        res = run_one(p, out, tag, rois)
        if res is None:
            continue
        for ltype, r in res.items():
            print('  [%s] diag=%s' % (ltype, r['diag']))
            for line in r['text']:
                print('   -', line)


if __name__ == '__main__':
    main()
