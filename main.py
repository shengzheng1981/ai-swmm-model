import os
import socket
import sys
import threading
import time
import traceback
from http.server import HTTPServer, SimpleHTTPRequestHandler
from socketserver import ThreadingMixIn

import webview

# 1. 兼容打包后dist资源路径
def get_app_root() -> str:
    """获取exe所在根目录（打包）/项目本地根目录（开发）"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    if hasattr(sys, "_MEIPASS"):
        return os.path.abspath(sys._MEIPASS)
    return os.path.abspath(".")

# 全局根目录
APP_ROOT = get_app_root()
sys.path.append(APP_ROOT)  # 确保能导入stgcn/swmm下的代码
# 全部外置资源路径，都在exe同级
DIST_FOLDER = os.path.join(APP_ROOT, "dist")
STGCN_FOLDER = os.path.join(APP_ROOT, "stgcn")
SWMM_FOLDER = os.path.join(APP_ROOT, "swmm")

# # 加入系统路径，保证能导入stgcn/swmm下的代码
# for candidate in [APP_ROOT, getattr(sys, "_MEIPASS", None), os.path.dirname(os.path.abspath(__file__))]:
#     if candidate and os.path.isdir(candidate) and candidate not in sys.path:
#         sys.path.append(candidate)

API_PORT = 5100    # 业务API固定端口，不改动
STATIC_PORT = 4200 # Angular静态页面独立端口



def collect_startup_diagnostics() -> str:
    """收集 API 启动前的关键路径和端口诊断信息。"""
    checks = []
    checks.append(f"APP_ROOT: {APP_ROOT}")
    checks.append(f"DIST_FOLDER exists: {os.path.isdir(DIST_FOLDER)}")
    checks.append(f"STGCN_FOLDER exists: {os.path.isdir(STGCN_FOLDER)}")
    checks.append(f"SWMM_FOLDER exists: {os.path.isdir(SWMM_FOLDER)}")
    checks.append(f"template.inp exists: {os.path.exists(os.path.join(SWMM_FOLDER, 'template.inp'))}")
    checks.append(f"runswmm.exe exists: {os.path.exists(os.path.join(SWMM_FOLDER, 'runswmm.exe'))}")
    checks.append(f"swmm5.dll exists: {os.path.exists(os.path.join(SWMM_FOLDER, 'swmm5.dll'))}")
    # checks.append(f"stgcn package spec: {importlib.util.find_spec('stgcn') is not None}")
    # checks.append(f"stgcn.stgcn_api spec: {importlib.util.find_spec('stgcn.stgcn_api') is not None}")

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("0.0.0.0", API_PORT))
            port_state = "available"
    except OSError as exc:
        port_state = f"unavailable: {exc}"

    checks.append(f"port {API_PORT}: {port_state}")
    return "\n".join(checks)

# --------------------------
# 线程1：启动原有5100 Flask API服务
# --------------------------
def run_api_service():
    diagnostics = collect_startup_diagnostics()
    print("启动 Flask API 服务...\n" + diagnostics)
    from stgcn.stgcn_api import start_api_server
    start_api_server()


# --------------------------
# 线程2：内置简易静态文件服务器（4200端口，只托管dist）
# --------------------------
class ThreadedStaticServer(ThreadingMixIn, HTTPServer):
    pass

def run_static_service():
    # 切换工作目录到dist，静态服务直接读取前端打包文件
    os.chdir(DIST_FOLDER)
    server = ThreadedStaticServer(("127.0.0.1", STATIC_PORT), SimpleHTTPRequestHandler)
    print(f"静态页面服务启动成功，端口：{STATIC_PORT}")
    server.serve_forever()

# --------------------------
# 主程序入口：启动双服务 + 弹出桌面窗口
# --------------------------
if __name__ == "__main__":
    try:
        # 启动5100业务API线程（守护线程，窗口关闭自动销毁）
        api_thread = threading.Thread(target=run_api_service)
        api_thread.daemon = True
        api_thread.start()

        # 启动4200静态页面线程
        static_thread = threading.Thread(target=run_static_service)
        static_thread.daemon = True
        static_thread.start()

        # 等待2秒，保证两个服务完全启动完成
        time.sleep(2)

        # webview窗口访问静态服务4200，前端页面自行请求5100接口
        webview.create_window(
            title="STGCN排水管网水位预测系统",
            url=f"http://127.0.0.1:{STATIC_PORT}",
            width=1400,
            height=900
        )
        webview.start()
    except Exception:
        print("程序启动失败", traceback.format_exc())
        raise