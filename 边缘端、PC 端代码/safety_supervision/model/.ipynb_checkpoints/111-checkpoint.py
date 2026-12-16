# 新建一个 test_version.py 文件
from rknn.api import RKNN

# 初始化时开启详细日志
rknn = RKNN(verbose=True)
# 初始化 RK3399Pro 运行时
ret = rknn.init_runtime(target='rk3399pro')
print("运行完成，查看日志开头的版本信息")