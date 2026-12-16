import cv2
import numpy as np
from evdev import InputDevice, ecodes

# ===================== 你的固定参数 =====================
SCREEN_W = 1920
SCREEN_H = 1080
VIDEO_W = 1520
TOUCH_DEV = "/dev/input/event4"

# 全局：原始触控坐标 + 屏幕映射坐标
raw_x, raw_y = -1, -1
show_x, show_y = -1, -1

# ===================== 只读触摸，不做复杂逻辑 =====================
def touch_thread():
    global raw_x, raw_y
    dev = InputDevice(TOUCH_DEV)
    while True:
        for event in dev.read_loop():
            if event.type == ecodes.EV_ABS:
                if event.code == ecodes.ABS_MT_POSITION_X:
                    raw_x = event.value
                elif event.code == ecodes.ABS_MT_POSITION_Y:
                    raw_y = event.value
                # 只在手指按下时记录一次
                elif event.code == ecodes.ABS_MT_TRACKING_ID and event.value != -1:
                    print("="*50)
                    print(f"📡 触控原始坐标 → X:{raw_x}   Y:{raw_y}")
                    break

# ===================== 显示窗口：看你点到哪了 =====================
def calibrate_window():
    global show_x, show_y
    cv2.namedWindow("touch_calibrate", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("touch_calibrate", SCREEN_W, SCREEN_H)

    while True:
        # 白底画布
        frame = np.ones((SCREEN_H, SCREEN_W, 3), dtype=np.uint8) * 255

        # 画分隔线：左1520 右400
        cv2.line(frame, (VIDEO_W, 0), (VIDEO_W, SCREEN_H), (0,0,255), 3)

        # 右侧画一个测试按钮块
        btn_x1, btn_y1 = 1600, 400
        btn_x2, btn_y2 = 1850, 600
        cv2.rectangle(frame, (btn_x1, btn_y1), (btn_x2, btn_y2), (0,255,0), -1)
        cv2.putText(frame, "TEST BTN", (1630, 510), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 3)

        # 如果你点了，画一个红点
        if raw_x != -1 and raw_y != -1:
            # 先按原始坐标画点（不缩放）
            cv2.circle(frame, (raw_x, raw_y), 10, (0,0,255), -1)
            cv2.putText(frame, f"raw:({raw_x},{raw_y})", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        cv2.imshow("touch_calibrate", frame)
        if cv2.waitKey(1) == 27:  # ESC退出
            break

    cv2.destroyAllWindows()

# ===================== 启动 =====================
import threading
if __name__ == "__main__":
    print("✅ 校准程序启动")
    print("👉 点屏幕四个角，看原始X/Y最大值")
    print("👉 点右侧绿色按钮，看是否点中")
    print("👉 ESC 退出")

    threading.Thread(target=touch_thread, daemon=True).start()
    calibrate_window()