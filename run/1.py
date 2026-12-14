import cv2
import numpy as np
import os

# 让程序在任意工作目录下启动都能找到 ./Palmprint 与 ./Pictures
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("./Palmprint", exist_ok=True)  # 全新克隆后该目录只有 .gitkeep

import tkinter as tk
from tkinter import ttk
from tkinter import scrolledtext
from tkinter import messagebox
from skimage import morphology
from ttkbootstrap import Style


def warn(message):
    """用对话框提示用户，避免缺图或缺摄像头时直接抛 traceback。"""
    messagebox.showwarning("提示", message)


def select_camera_index():
    """自动选择一个可用的摄像头。

    当存在多个摄像头时，优先选择外接 USB 摄像头（Windows 通常会给它分配比内置
    摄像头更高的索引）；当只有一个摄像头时，直接使用它（即内置摄像头）。若无法
    确认任何摄像头，则回退到索引 0。
    """
    candidates = []
    for idx in range(0, 5):
        try:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        except Exception:
            continue
        if not cap.isOpened():
            cap.release()
            continue
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            candidates.append(idx)
    chosen = candidates[-1] if candidates else 0
    print("selected camera index:", chosen)
    return chosen


def paizhao():
    cap = cv2.VideoCapture(select_camera_index(), cv2.CAP_DSHOW)  # 有外接摄像头则用外接，否则用内置摄像头
    if not cap.isOpened():
        warn("没有检测到可用的摄像头。请连接摄像头后重试。")
        return

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            warn("摄像头读取失败，可能被其他程序占用。")
            break

        cv2.imshow("capture", frame)
        k = cv2.waitKey(1)

        try:
            if cv2.getWindowProperty("capture", cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:  # 窗口已被关闭
            break

        if k == ord(' '):
            cv2.imwrite("./Palmprint/1.bmp", frame)
            print("saved ./Palmprint/1.bmp")
            break
        elif k == 27:
            break

    cap.release()
    try:
        cv2.destroyWindow("capture")
    except cv2.error:
        pass


def Low_pass_Gausian_process(img, D0):
    a = img.shape
    if len(a) == 3:
        rows, cols = img.shape[:2]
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
        # scikit-image ≥0.26 用 max_size 取代 min_size；39 与旧的 min_size=40 等价
        conective = morphology.remove_small_objects(i > 0, max_size=39, connectivity=1)
        con.append(conective)
    line = (np.sum(con, axis=0) / len(con))
    return line


def load_capture():
    """读取掌纹录入结果；缺图时给出提示而不是让 cvtColor 抛异常。"""
    img = cv2.imread("./Palmprint/1.bmp")
    if img is None:
        warn("还没有掌纹图像。请先点击「掌纹录入」拍摄一张掌纹。")
        return None
    return img


def chuli():
    if (bookChosen1.current() == 0):
        chuli1()
    elif (bookChosen1.current() == 1):
        chuli2()
    else:
        chuli3()


def chuli1():
    img = load_capture()
    if img is None:
        return
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    equalize = cv2.equalizeHist(gray)
    cv2.imwrite("./Palmprint/gray.bmp", equalize)
    cv2.imwrite("./Palmprint/Figure.png", equalize)
    img1 = cv2.imread("./Palmprint/gray.bmp")
    cv2.imshow('gray', img1)


def chuli2():
    img = load_capture()
    if img is None:
        return
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    equalize = cv2.equalizeHist(gray)
    res = preprocess(equalize)
    cv2.imwrite("./Palmprint/lowpass.bmp", res)
    cv2.imwrite("./Palmprint/Figure.png", res)
    img1 = cv2.imread("./Palmprint/lowpass.bmp")
    cv2.imshow('lowpass', img1)


def chuli3():
    img = load_capture()
    if img is None:
        return
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    equalize = cv2.equalizeHist(gray)
    res1 = process(equalize)
    cv2.imwrite("./Palmprint/gabor.bmp", res1 * 255)
    cv2.imwrite("./Palmprint/Figure.png", res1 * 255)
    img1 = cv2.imread("./Palmprint/gabor.bmp")
    cv2.imshow('gabor', img1)


def zhangwen():
    img111 = cv2.imread("./Pictures/introduce.png")
    if img111 is None:
        warn("找不到 ./Pictures/introduce.png，请确认图片资源完整。")
        return
    cv2.imshow('palmprint introduce', img111)


lsPointsChoose = []
tpPointsChoose = []
pointsCount = 0
roi_ready = False  # 本轮是否成功圈选了 ROI（由 ROI_byMouse 置位）


def on_mouse(event, x, y, flags, param):
    global point1
    global lsPointsChoose, tpPointsChoose  # 存入选择的点
    global pointsCount  # 对鼠标按下的点计数
    img2 = img.copy()  # 每次都在原图上重画，避免轨迹累积

    # -------------------------单击 添加轨迹点-----------------------------
    if event == cv2.EVENT_LBUTTONDOWN:
        pointsCount += 1
        point1 = (x, y)
        cv2.circle(img2, point1, 10, (0, 255, 0), 2)
        lsPointsChoose.append([x, y])  # 用于转化为 ndarray 提取多边形 ROI
        tpPointsChoose.append((x, y))  # 用于画点
        for i in range(len(tpPointsChoose) - 1):
            cv2.line(img2, tpPointsChoose[i], tpPointsChoose[i + 1], (0, 0, 255), 2)
        cv2.imshow('src', img2)

    # -------------------------右键按下清除轨迹-----------------------------
    if event == cv2.EVENT_RBUTTONDOWN:
        pointsCount = 0
        tpPointsChoose = []
        lsPointsChoose = []
        cv2.imshow('src', img2)

    # -------------------------双击 结束选取-----------------------------
    if event == cv2.EVENT_LBUTTONDBLCLK:
        ROI_byMouse(img)
        pointsCount = 0
        tpPointsChoose = []
        lsPointsChoose = []
        cv2.imshow('src', img2)


def ROI_byMouse(img):
    """把鼠标点成的多边形作为 ROI，保存 ROI.png 并置位 roi_ready。"""
    global ROI, mask2, roi_ready
    if len(lsPointsChoose) < 3:
        warn("请至少点击 3 个点，再双击闭合选线区域。")
        return

    mask = np.zeros(img.shape, np.uint8)
    pts = np.array([lsPointsChoose], np.int32).reshape((-1, 1, 2))  # 顶点集 -> N×1×2 矩阵

    mask = cv2.polylines(mask, [pts], True, (255, 255, 255))   # 画多边形
    mask2 = cv2.fillPoly(mask, [pts], (255, 255, 255))         # 填充多边形

    contours, _ = cv2.findContours(cv2.cvtColor(mask2, cv2.COLOR_BGR2GRAY), cv2.RETR_TREE,
                                   cv2.CHAIN_APPROX_NONE)
    if not contours:
        warn("选线区域无效，请重新圈选。")
        return

    print("ROIarea:", cv2.contourArea(contours[0]))
    ROI = cv2.bitwise_and(mask2, img)
    cv2.imwrite('./Palmprint/ROI.png', ROI)
    cv2.imshow('ROI', ROI)
    roi_ready = True


def shouxiang():
    if (bookChosen3.current() == 0):
        text3.configure(state='normal')
        shengmingxian()
        text3.configure(state='disabled')
    elif (bookChosen3.current() == 1):
        text3.configure(state='normal')
        zhihuixian()
        text3.configure(state='disabled')
    else:
        text3.configure(state='normal')
        ganqingxian()
        text3.configure(state='disabled')


def pick_line_roi():
    """显示掌纹图供鼠标选线，返回选线区域内的轮廓列表；失败返回 None。

    与原始实现保持一致：Figure.png -> 鼠标圈选 -> ROI.png -> 膨胀 -> 二值化 -> 找轮廓。
    """
    global img, roi_ready
    img = cv2.imread('./Palmprint/Figure.png')
    if img is None:
        warn("还没有预处理结果。请先点击「预处理展示」生成掌纹图。")
        return None

    roi_ready = False
    cv2.namedWindow('src')
    cv2.setMouseCallback('src', on_mouse)
    cv2.imshow('src', img)
    cv2.waitKey(0)

    if not roi_ready:
        warn("还没有圈选选线区域。请在掌纹图上沿目标线点击若干点，然后双击闭合。")
        return None

    img0 = cv2.imread('./Palmprint/ROI.png')
    if img0 is None:
        warn("ROI 图像读取失败，请重新圈选。")
        return None

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    img1 = cv2.dilate(img0, kernel, iterations=1)
    _, thresh = cv2.threshold(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), 127, 255, 0)  # 二值化
    contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)   # 轮廓信息
    if not contours:
        warn("选线区域内没有可用轮廓，请重新圈选。")
        return None
    return contours


def shengmingxian():
    contours = pick_line_roi()
    if contours is None:
        return

    if (int(len(contours)) > 5):  # 1
        text3.delete('1.0', tk.END)
        text3.insert('insert', '生命线出现断裂情况，对于这种情况，')
        text3.insert('insert', '好的一方面在于，这表示生命的轨迹之中不至于一味的毫无生机。')
        text3.insert('insert', '同时，这也意味着，断裂开来的部分说明了某个时期可能会出现一些疾病。' + '\n')
    else:
        text3.delete('1.0', tk.END)
    total = 0
    for i in range(len(contours)):
        total = total + cv2.contourArea(contours[i])
    if (total > 300):
        text3.insert('insert', '生命线相对较长，意味着生命能力旺盛，')
        text3.insert('insert', '意志坚定，做事情充满活力。也意味着健康长寿。' + '\n')
    else:
        text3.insert('insert', '生命线相对较短，较细，')
        text3.insert('insert', '说明身体可能较为虚弱，意志相对薄弱，')
        text3.insert('insert', '性格方面会胆小害羞，相对内向。' + '\n')


def calc(contour):
    M = cv2.moments(contour)
    if M['m00'] == 0:  # 退化轮廓，避免除零
        return 0, 0
    cx = int(M['m10'] / M['m00'])
    cy = int(M['m01'] / M['m00'])
    return cx, cy


def zhihuixian():
    contours = pick_line_roi()
    if contours is None:
        return

    if (int(len(contours)) > 5):  # 4
        text3.delete('1.0', tk.END)
        text3.insert('insert', '智慧线断断续续，表明这个人是个拖延、迟钝的人，很难做出决定。')
        text3.insert('insert', '断开的智慧线也揭示一个宿命论的人生观，这种人生观的形成通常都是')
        text3.insert('insert', '由于此人生命中的某一个悲剧事件，而他无法从这个痛苦心情中真正解脱出来' + '\n')
    else:
        text3.delete('1.0', tk.END)
    areas = []
    cy_list = []
    total = 0
    for i in range(len(contours)):
        area = cv2.contourArea(contours[i])
        cx, cy = calc(contours[i])
        cy_list.append(cy)
        areas.append(area)
        total = total + area
    if (total > 1100 and total <= 1300):
        text3.insert('insert', '智慧线相对较长，意味着这个人头脑控制着他的感情，不会意气用事。' + '\n')
    elif (total > 1300):
        text3.insert('insert', '智慧线很长，意味着这个人通常具有着很强的科学和数学的才能，')
        text3.insert('insert', '也预示着智慧和逻辑思维的头脑。' + '\n')
    else:
        text3.insert('insert', '智慧线相对较短，可能说明这个人相对思维比较简单，单纯不复杂。')
        text3.insert('insert', '也说明这个人有着实用主义的倾向。' + '\n')
    max_idx = int(np.argmax(np.array(areas)))
    kk = cy_list[max_idx]  # 最大面积轮廓的质心纵坐标
    print("centroid y:", kk)
    if (100 < kk < 140):
        text3.insert('insert', '这个人有很生动的想象力，但是又被他性格中的一面所磨合。' + '\n')
    elif (140 < kk < 180):
        text3.insert('insert', '想象力时时都会像脱缰的野马，但是它通常')
        text3.insert('insert', '都能被用在好的方面，比如写作和绘画' + '\n')
    elif (kk < 100):
        text3.insert('insert', '这个人非常平衡和谐，能够从正反两方面看待事物' + '\n')
    else:
        text3.insert('insert', '标志着财务上的成功' + '\n')


def jianjie():
    text3.configure(state='normal')
    text3.delete('1.0', tk.END)
    if (bookChosen3.current() == 0):
        text3.insert('insert', '生命线，不会告诉你一个人能活多久，但是它能够揭示一个人所蕴含的生命能量。')
        text3.insert('insert', '一条生命线在手掌中呈现中途断掉的特征，假如它深且清晰，表明一个鲁莽的个性；')
        text3.insert('insert', '假如它即短又软弱无力，表明他们对周围的现实世界不感兴趣。一条长长的生命线，')
        text3.insert('insert', '线条深刻而清晰，表示一个充满活力的生命' + '\n')
    elif (bookChosen3.current() == 1):
        text3.insert('insert', '智慧线位于手指下方，感情线和生命线之间。这条线代表智力、理解力和思维能力，')
        text3.insert('insert', '并且揭示一个人在这个方面的长处和短处以及潜力。' + '\n')
    else:
        text3.insert('insert', '感情线为我们提供一个人接受或拒绝爱、如何对待他所爱的人，以及为什么他会这样做的线索。')
        text3.insert('insert', '感情线泄漏的是一个人情感的内容，它是一条在人的一生的生命里程中有可能大起大落、出现')
        text3.insert('insert', '戏剧性变化的线条和结构之一。' + '\n')
    text3.configure(state='disabled')


def heart_line_branch(cx_avg):
    """感情线质心分支：'A' 内向稳重 / 'B' 热情自我 / 'C' 忠诚独立。"""
    if 225 < cx_avg < 275:
        return 'A'
    if cx_avg > 275:
        return 'B'
    return 'C'


def ganqingxian():
    contours = pick_line_roi()
    if contours is None:
        return

    if (int(len(contours)) > 5):  # 3
        text3.delete('1.0', tk.END)
        text3.insert('insert', '感情线断断续续，表明在爱情方面的失意，也告诉我们一个小心谨慎的天性。 ')
        text3.insert('insert', '这类人不相信爱，尽管他们不顾一切去寻找爱。这就好像他们的心智被阻断了一样，')
        text3.insert('insert', '无法自由去爱。' + '\n')
    else:
        text3.delete('1.0', tk.END)
    total = 0
    cx_sum = 0
    for i in range(len(contours)):
        area = cv2.contourArea(contours[i])
        cx, cy = calc(contours[i])
        total = total + area
        cx_sum = cx_sum + cx
    cx_avg = cx_sum / len(contours)  # 三条分支统一用「质心横坐标平均值」判断
    print("total area:", total, "avg cx:", round(cx_avg, 1))
    branch = heart_line_branch(cx_avg)
    if (branch == 'A'):
        text3.insert('insert', '这类人在一段关系中表现的会更显示一些，而且要求也较少。')
        text3.insert('insert', '这个人在与配偶的交往之中比较内向，他们能够关心他人，')
        text3.insert('insert', '而且有能力发展出一份持久的关系' + '\n')
    elif (branch == 'B'):
        text3.insert('insert', '这类人群可能是充满激情、充满爱的，但却有些自私，')
        text3.insert('insert', '他们太多地考虑自己。他们不是感情外露的人，但是，对理解')
        text3.insert('insert', '他们的伴侣，他们私下里会是非常棒的爱人。' + '\n')
    else:
        text3.insert('insert', '对于异性来说，这个人在感情上是真实而忠诚的。')
        text3.insert('insert', '忠实于很阴在他们看来事关重大，而他们也永远不愿意做别人踏脚的垫子。')
        text3.insert('insert', '他们总是要在一定程度上保持自己的独立性，但是同时会把')
        text3.insert('insert', '与伴侣的关系放在第一重要的位置上考虑。' + '\n')

    if (total > 1200 and total <= 1800):
        text3.insert('insert', '感情线相对较长。' + '\n')
    elif (total > 1800):
        text3.insert('insert', '感情线很长，表明这个人可能具有嫉妒倾向，而且需要控制他的伴侣。' + '\n')
    else:
        text3.insert('insert', '感情线瘦弱单薄，缺少分叉和支线，意味着这个人的脆弱和对爱情的冷漠')
        text3.insert('insert', '这条线躺在那里只是为了表现它的瘦弱美，别无其他用途' + '\n')


style = Style(theme='superhero')
gui = style.master
gui.title("手相算命系统")
gui.resizable(0, 0)
gui.iconbitmap('./Pictures/palm.ico')

button10 = ttk.Button(gui, text="掌纹录入", style='info.Outline.TButton', width=15, command=paizhao)
button10.grid(column=2, row=1)
button2 = ttk.Button(gui, text="预处理展示", style='info.Outline.TButton', width=15, command=chuli)
button2.grid(column=3, row=1, padx=5)
ttk.Label(gui, text="请选择掌纹图像预处理方式:").grid(column=0, row=0, pady=10, padx=10, sticky='W')
# Adding a Combobox
book1 = tk.StringVar()
bookChosen1 = ttk.Combobox(gui, width=16, textvariable=book1)
bookChosen1['values'] = ('灰度', '低通滤波器', 'gabor滤波器')
bookChosen1.grid(column=0, row=1, pady=5)
bookChosen1.current(0)  # 设置初始显示值，值为元组['values']的下标
bookChosen1.config(state='readonly')

ttk.Label(gui, text="请选择想要分析的手掌纹线:").grid(column=0, row=3, pady=15, padx=10, sticky='W')

button30 = ttk.Button(gui, text="线条介绍", style='info.Outline.TButton', width=15, command=jianjie)
button30.grid(column=2, row=4, pady=5, padx=5)
button40 = ttk.Button(gui, text="掌纹分布", style='info.Outline.TButton', width=15, command=zhangwen)
button40.grid(column=3, row=4, pady=5, padx=5)

ttk.Label(gui, text="").grid(row=5, column=0, pady=2, padx=10, sticky='W')

button3 = ttk.Button(gui, text="开始看手相", style='primary.Outline.TButton', width=37, command=shouxiang)
button3.grid(column=2, row=6, pady=5, padx=5, columnspan=3)
book3 = tk.StringVar()
bookChosen3 = ttk.Combobox(gui, width=14, textvariable=book3)
bookChosen3['values'] = ('生命线', '智慧线', '感情线')
bookChosen3.grid(column=0, row=4)
bookChosen3.current(0)
bookChosen3.config(state='readonly')

ttk.Label(gui, text="看手相结果").grid(row=6, column=0, pady=20, padx=10, sticky='W')
text3 = scrolledtext.ScrolledText(gui, width=65, height=10, wrap=tk.WORD)
text3.grid(column=0, row=8, sticky='WE', columnspan=4, padx=10, pady=10)
text3.configure(state='disabled')
gui.mainloop()
# python3: input("please input any key to exit!")