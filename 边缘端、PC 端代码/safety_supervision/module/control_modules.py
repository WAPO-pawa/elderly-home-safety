import time
import serial
import threading

# 全局配置
lock = threading.Lock()  # 串口锁
BAUDRATE = 9600
PORT = '/dev/ttyS0'
SERIAL_INSTANCE = None  # 全局串口实例
DEVICE_TIMEOUT = {
    "illuminator": 0.5,   # 光照传感器
    "big_light": 0.2,     # 三色灯
    "body_detection": 0.2,# 人体传感器
    "fan": 0.2,            # 风扇
    "door_lock": 0.2
}

def init_serial():
    global SERIAL_INSTANCE
    if SERIAL_INSTANCE is None or not SERIAL_INSTANCE.is_open:
        try:
            SERIAL_INSTANCE = serial.Serial(
                port=PORT,
                baudrate=BAUDRATE,
                timeout=0.2
            )
            print("串口初始化成功")
        except Exception as e:
            print(f"串口初始化失败：{e}")
            SERIAL_INSTANCE = None

def send_ser_cmd(device_type, command):
    if device_type not in DEVICE_TIMEOUT:
        print(f"错误：未配置{device_type}的超时时间")
        return
    timeout = DEVICE_TIMEOUT[device_type]
    if SERIAL_INSTANCE is None or not SERIAL_INSTANCE.is_open:
        init_serial()
        if SERIAL_INSTANCE is None:
            print("串口未就绪，指令发送失败")
            return
    try:
        with lock:
            SERIAL_INSTANCE.timeout = timeout  # 设置当前指令的超时时间
            SERIAL_INSTANCE.flushInput()       # 清空输入缓存
            SERIAL_INSTANCE.flushOutput()      # 清空输出缓存
            cmd = bytes.fromhex(command)  # 转字节
            SERIAL_INSTANCE.write(cmd)    # 发送指令
    except Exception as e:
        print(f"串口指令发送失败（设备：{device_type}）：{e}")

# ===================== 光照传感器控制 =====================
class Illuminator_control(threading.Thread):
    def __init__(self):
        super(Illuminator_control, self).__init__()
        self.working = True
        
    def get_beam_data(self, command='0C 03 00 00 00 02 C5 16'):
        beam_var = None
        try:
            send_ser_cmd("illuminator", command)
            with lock:
                data = SERIAL_INSTANCE.read(9)  # 读取9字节数据
            if data:
                data_hex = data.hex()
                if data_hex.startswith('0c') and len(data_hex) >= 14:
                    beam_var = int(data_hex[6:14], 16)  # 解析光照值
        except Exception as e:
            print(f'beam_data_error: {str(e)}')
        return beam_var

    def run(self):
        init_serial()  
        try:
            while self.working:
                beam_var = self.get_beam_data()
                print(f"光照值：{beam_var}")
                time.sleep(1) 
        except Exception as e:
            print(f'ill_run_error: {str(e)}')
        
    def iclose(self):
        try:
            self.working = False
            print("光照采集已停止")
        except Exception as e:
            print(f'ill_iclose_error: {str(e)}')

# ===================== 三色灯控制 =====================
class Big_light:
    def __init__(self):
        init_serial()  
        
    def y_light_open(self, command='01 05 00 11 FF 00 DC 3F'):
        try:
            send_ser_cmd("big_light", command) 
        except Exception as e:
            print(f'y_light_open_error: {str(e)}')
    
    def y_light_close(self, command='01 05 00 11 00 00 9D CF'):
        try:
            send_ser_cmd("big_light", command)
        except Exception as e:
            print(f'y_light_close_error: {str(e)}') 
            
    def r_light_open(self, command='01 05 00 10 FF 00 8D FF'):
        try:
            send_ser_cmd("big_light", command)
        except Exception as e:
            print(f'r_light_open_error: {str(e)}')
    
    def r_light_close(self, command='01 05 00 10 00 00 CC 0F'):
        try:
            send_ser_cmd("big_light", command)
        except Exception as e:
            print(f'r_light_close_error: {str(e)}')

# ===================== 门锁控制 =====================
class Door_lock:
    def __init__(self):
        init_serial()
        
    def lock_open(self, command='01 05 00 13 FF 00 7D FF'):
        try:
            send_ser_cmd("door_lock", command)
        except Exception as e:
            print(f'lock_open_error: {str(e)}')
            
    def lock_close(self, command='01 05 00 13 00 00 3C 0F'):
        try:
            send_ser_cmd("door_lock", command)
        except Exception as e:
            print(f'lock_open_error: {str(e)}')

# ===================== 人体红外传感器控制 =====================
class Body_detection:
    def __init__(self):
        init_serial()  
        
    def get_data(self, command='01 01 00 00 00 07 7D C8'): 
        # 读取人体检测状态：0=检测到，1=未检测到，-1=异常
        status_var = -1
        try:
            send_ser_cmd("body_detection", command)
            with lock:
                data = SERIAL_INSTANCE.read(6)  # 读取6字节数据
            if data:
                data_hex = data.hex()
                print(f'result: {data_hex}')
                if len(data_hex) >= 8 and data_hex[0:6] == '010101':
                    status_var = int(data_hex[6:8], 16)
                    if status_var == 0:
                        print(f"检测到人体，返回值 {status_var}")
                    else:
                        print(f"未检测到人体，返回值 {status_var}")
                else:
                    print('传输故障：数据格式异常')
        except Exception as e:
            print(f'传输故障: {str(e)}')
        return status_var

# ===================== 风扇控制 =====================
class Fan_control:
    def __init__(self):
        init_serial()  

    def power_on(self):
        """风扇通电"""
        send_ser_cmd("fan", '01 05 00 15 FF 00 9D FE')  

    def power_off(self):
        """风扇断电"""
        send_ser_cmd("fan", '01 05 00 15 00 00 DC 0E')

    def level_up(self):
        """风扇高电平"""
        send_ser_cmd("fan", '01 05 00 16 FF 00 6D FE')

    def level_down(self):
        """风扇低电平"""
        send_ser_cmd("fan", '01 05 00 16 00 00 2C 0E')

    def fopen(self):
        """风扇启动+升档（高电平0.3s后低电平）"""
        self.level_up()
        time.sleep(0.3)
        self.level_down()
        
    def light(self):
        """风扇氛围灯（高电平1s后低电平）"""
        self.level_up()
        time.sleep(1)
        self.level_down()

    def fclose(self):
        """关闭风扇"""
        try:
            self.power_off()
            print("风扇已关闭")
        except Exception as e:
            print(f"风扇关闭失败：{str(e)}")

# ===================== 串口关闭 =====================
def close_serial():
    global SERIAL_INSTANCE
    if SERIAL_INSTANCE and SERIAL_INSTANCE.is_open:
        SERIAL_INSTANCE.close()
        print("串口已关闭")