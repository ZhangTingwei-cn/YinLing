import cv2
import numpy as np
import time
import threading
import math

class CameraRangingSystem:
    def __init__(self):
        self.camera_count = 0
        self.camera_specs = []
        self.active_cameras = []
        self.ranging_mode = "none"  # "monocular", "binocular", "stereo_sync"
        self.running = False
        
        # 测距参数
        self.known_width = 15.0  # 已知物体宽度（厘米）
        self.focal_length = 800  # 相机焦距（像素）
        self.baseline = 0.1  # 双目基线距离（米）
        
        # 用于单目测距的标定
        self.calibration_done = False
        
    def detect_cameras(self):
        """检测系统中可用的摄像头数量和规格"""
        print("正在检测摄像头...")
        
        max_test = 10  # 最多测试10个摄像头索引
        camera_indices = []
        
        for i in range(max_test):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                # 获取摄像头规格
                width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                fps = cap.get(cv2.CAP_PROP_FPS)
                
                specs = {
                    'index': i,
                    'width': int(width),
                    'height': int(height),
                    'fps': fps,
                    'is_stereo': False
                }
                
                # 检测是否为同步双目摄像头（宽度是高度的2倍）
                if width > height and abs(width / height - 2) < 0.1:
                    specs['is_stereo'] = True
                    specs['mode'] = 'stereo_sync'
                
                self.camera_specs.append(specs)
                camera_indices.append(i)
                cap.release()
            else:
                break
        
        self.camera_count = len(camera_indices)
        print(f"检测到 {self.camera_count} 个摄像头")
        
        for i, spec in enumerate(self.camera_specs):
            print(f"摄像头 {i}: 分辨率 {spec['width']}x{spec['height']}, FPS: {spec['fps']:.1f}, 类型: {'同步双目' if spec['is_stereo'] else '单目'}")
        
        return self.camera_count > 0
    
    def determine_ranging_mode(self):
        """根据摄像头配置确定测距模式"""
        if self.camera_count == 0:
            self.ranging_mode = "none"
            return False
            
        # 检查是否有同步双目摄像头
        stereo_sync_cameras = [spec for spec in self.camera_specs if spec['is_stereo']]
        if stereo_sync_cameras:
            self.ranging_mode = "stereo_sync"
            print("使用同步双目测距模式")
            return True
            
        # 检查是否有多个摄像头
        if self.camera_count >= 2:
            self.ranging_mode = "binocular"
            print("使用双目测距模式")
            return True
            
        # 默认使用单目测距
        self.ranging_mode = "monocular"
        print("使用单目测距模式")
        return True
    
    def calibrate_monocular(self, cap):
        """单目摄像头标定"""
        print("正在进行单目标定...")
        print("请将已知宽度的物体放在已知距离处（例如：A4纸宽度21cm，距离50cm）")
        print("按 'c' 键完成标定，按 'q' 键退出")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # 图像处理
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blurred, 50, 150)
            
            # 查找轮廓
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                max_contour = max(contours, key=cv2.contourArea)
                (x, y, w, h) = cv2.boundingRect(max_contour)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
                # 显示标定提示
                cv2.putText(frame, "标定中 - 请将物体放在已知位置", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"物体像素宽度: {w}px", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow("Calibration", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('c') and contours:
                # 计算焦距
                known_distance = float(input("请输入物体到相机的实际距离（厘米）: "))
                self.known_width = float(input("请输入物体的实际宽度（厘米）: "))
                
                max_contour = max(contours, key=cv2.contourArea)
                (x, y, w, h) = cv2.boundingRect(max_contour)
                self.focal_length = (w * known_distance) / self.known_width
                
                print(f"标定完成！焦距: {self.focal_length:.2f}px")
                print(f"已知宽度: {self.known_width:.2f}cm")
                self.calibration_done = True
                break
                
            elif key == ord('q'):
                break
        
        cv2.destroyWindow("Calibration")
        return self.calibration_done
    
    def calculate_monocular_distance(self, frame):
        """单目测距计算"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            max_contour = max(contours, key=cv2.contourArea)
            (x, y, w, h) = cv2.boundingRect(max_contour)
            
            if w > 0:
                # 使用相似三角形计算距离
                distance = (self.known_width * self.focal_length) / w
                return distance, (x, y, w, h)
        
        return None, None
    
    def process_monocular(self, camera_index):
        """处理单目摄像头"""
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print(f"无法打开摄像头 {camera_index}")
            return
            
        # 设置摄像头参数
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # 进行标定
        if not self.calibration_done:
            if not self.calibrate_monocular(cap):
                cap.release()
                return
        
        print("单目测距系统启动，按 'q' 键退出")
        
        while self.running:
            ret, frame = cap.read()
            if not ret:
                break
                
            # 计算距离
            distance, bbox = self.calculate_monocular_distance(frame)
            
            # 显示结果
            if distance is not None and bbox is not None:
                x, y, w, h = bbox
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, f"距离: {distance:.2f} cm", (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.putText(frame, "单目测距模式", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.imshow(f"Monocular Camera {camera_index}", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False
                break
        
        cap.release()
        cv2.destroyWindow(f"Monocular Camera {camera_index}")
    
    def process_binocular(self):
        """处理双目摄像头"""
        print("双目测距系统启动，按 'q' 键退出")
        
        # 打开两个摄像头
        cap1 = cv2.VideoCapture(0)
        cap2 = cv2.VideoCapture(1)
        
        if not cap1.isOpened() or not cap2.isOpened():
            print("无法打开双目摄像头")
            return
            
        # 设置摄像头参数
        for cap in [cap1, cap2]:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # 创建SGBM立体匹配对象
        stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=96,
            blockSize=9,
            P1=8*3*9**2,
            P2=32*3*9**2,
            disp12MaxDiff=1,
            uniquenessRatio=15,
            speckleWindowSize=100,
            speckleRange=32,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )
        
        while self.running:
            ret1, frame1 = cap1.read()
            ret2, frame2 = cap2.read()
            
            if not ret1 or not ret2:
                break
                
            # 转换为灰度图
            gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
            
            # 计算视差图
            disparity = stereo.compute(gray1, gray2)
            
            # 归一化视差图以便显示
            disparity_normalized = cv2.normalize(disparity, None, alpha=0, beta=255, 
                                               norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            
            # 计算深度图
            depth_map = np.zeros_like(disparity, dtype=np.float32)
            mask = disparity > 0
            depth_map[mask] = (self.focal_length * self.baseline * 100) / disparity[mask]  # 转换为厘米
            
            # 找到最近的物体
            min_depth = np.min(depth_map[mask]) if np.any(mask) else 0
            
            # 显示结果
            cv2.putText(frame1, "左摄像头", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(frame2, "右摄像头", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            if np.any(mask):
                cv2.putText(frame1, f"最近距离: {min_depth:.2f} cm", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow("Left Camera", frame1)
            cv2.imshow("Right Camera", frame2)
            cv2.imshow("Disparity Map", disparity_normalized)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False
                break
        
        cap1.release()
        cap2.release()
        cv2.destroyAllWindows()
    
    def process_stereo_sync(self, camera_index):
        """处理同步双目摄像头"""
        print("同步双目测距系统启动，按 'q' 键退出")
        
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print(f"无法打开同步双目摄像头 {camera_index}")
            return
            
        # 设置摄像头参数
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)  # 左右各640
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # 创建SGBM立体匹配对象
        stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=96,
            blockSize=9,
            P1=8*3*9**2,
            P2=32*3*9**2,
            disp12MaxDiff=1,
            uniquenessRatio=15,
            speckleWindowSize=100,
            speckleRange=32,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )
        
        while self.running:
            ret, frame = cap.read()
            if not ret:
                break
                
            # 分割左右图像
            width = frame.shape[1]
            left_frame = frame[:, :width//2]
            right_frame = frame[:, width//2:]
            
            # 转换为灰度图
            gray_left = cv2.cvtColor(left_frame, cv2.COLOR_BGR2GRAY)
            gray_right = cv2.cvtColor(right_frame, cv2.COLOR_BGR2GRAY)
            
            # 计算视差图
            disparity = stereo.compute(gray_left, gray_right)
            
            # 归一化视差图以便显示
            disparity_normalized = cv2.normalize(disparity, None, alpha=0, beta=255, 
                                               norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            
            # 计算深度图
            depth_map = np.zeros_like(disparity, dtype=np.float32)
            mask = disparity > 0
            depth_map[mask] = (self.focal_length * self.baseline * 100) / disparity[mask]  # 转换为厘米
            
            # 找到最近的物体
            min_depth = np.min(depth_map[mask]) if np.any(mask) else 0
            
            # 显示结果
            cv2.putText(left_frame, "左摄像头", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(right_frame, "右摄像头", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            if np.any(mask):
                cv2.putText(left_frame, f"最近距离: {min_depth:.2f} cm", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow("Left Camera", left_frame)
            cv2.imshow("Right Camera", right_frame)
            cv2.imshow("Disparity Map", disparity_normalized)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def start(self):
        """启动测距系统"""
        # 检测摄像头
        if not self.detect_cameras():
            print("未检测到摄像头")
            return
            
        # 确定测距模式
        if not self.determine_ranging_mode():
            print("无法确定测距模式")
            return
            
        self.running = True
        
        # 根据模式启动相应的处理线程
        if self.ranging_mode == "monocular":
            # 使用第一个摄像头
            thread = threading.Thread(target=self.process_monocular, args=(0,))
            thread.start()
            
        elif self.ranging_mode == "binocular":
            # 使用前两个摄像头
            thread = threading.Thread(target=self.process_binocular)
            thread.start()
            
        elif self.ranging_mode == "stereo_sync":
            # 使用第一个同步双目摄像头
            stereo_camera = next(spec for spec in self.camera_specs if spec['is_stereo'])
            thread = threading.Thread(target=self.process_stereo_sync, args=(stereo_camera['index'],))
            thread.start()
    
    def stop(self):
        """停止测距系统"""
        self.running = False
        cv2.destroyAllWindows()

def main():
    print("=" * 50)
    print("        智能摄像头测距系统        ")
    print("=" * 50)
    print("功能特点:")
    print("1. 自动检测摄像头数量和规格")
    print("2. 根据摄像头配置自动切换测距算法")
    print("3. 支持单目、双目、同步双目三种模式")
    print("4. 实时显示测距结果")
    print("\n操作说明:")
    print("- 单目模式: 需要先进行标定")
    print("- 双目模式: 自动计算视差和深度")
    print("- 按 'q' 键退出系统")
    print("=" * 50)
    
    # 创建并启动系统
    system = CameraRangingSystem()
    system.start()
    
    # 等待用户输入退出
    try:
        while system.running:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n正在关闭系统...")
        system.stop()

if __name__ == "__main__":
    main()