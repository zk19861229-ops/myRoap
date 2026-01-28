#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频人物换脸工具 - 后端服务
使用 Flask 和 InsightFace 实现
"""

import os
import cv2
import tempfile
import shutil
from flask import Flask, render_template, request, redirect, url_for, send_file, jsonify
from flask_cors import CORS
import insightface
from insightface.app import FaceAnalysis
from insightface.data import get_image as ins_get_image

app = Flask(__name__)
CORS(app)

# 配置
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}
ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER

# 确保目录存在
for folder in [UPLOAD_FOLDER, OUTPUT_FOLDER]:
    if not os.path.exists(folder):
        os.makedirs(folder)

# 加载 InsightFace 模型
try:
    app_face = FaceAnalysis(name='buffalo_l')
    app_face.prepare(ctx_id=0, det_size=(640, 640))
    # 构建inswapper_128.onnx的完整路径
    model_path = os.path.expanduser('~/.insightface/models/inswapper_128.onnx')
    swapper = insightface.model_zoo.get_model(model_path)
except Exception as e:
    print(f"模型加载失败: {e}")
    print("请确保已安装 InsightFace 并下载所需模型")

def allowed_file(filename, allowed_extensions):
    """检查文件扩展名是否被允许"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions

def extract_frames(video_path, output_dir, frame_rate=30):
    """从视频中提取帧"""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise Exception("无法打开视频文件")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps

    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_filename = os.path.join(output_dir, f"frame_{count:06d}.jpg")
        cv2.imwrite(frame_filename, frame)
        count += 1

    cap.release()
    return count, fps

def create_video_from_frames(frames_dir, output_path, fps=30):
    """将帧合成为视频"""
    frame_files = sorted([f for f in os.listdir(frames_dir) if f.endswith('.jpg')])
    if not frame_files:
        raise Exception("没有找到帧文件")

    first_frame = cv2.imread(os.path.join(frames_dir, frame_files[0]))
    height, width, _ = first_frame.shape

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for frame_file in frame_files:
        frame_path = os.path.join(frames_dir, frame_file)
        frame = cv2.imread(frame_path)
        out.write(frame)

    out.release()

def swap_face_in_frame(frame, source_face, app_face, swapper):
    """在单帧中进行人脸替换"""
    faces = app_face.get(frame)
    if len(faces) == 0:
        return frame

    result = frame.copy()
    for face in faces:
        result = swapper.get(result, face, source_face, paste_back=True)

    return result

def process_video(video_path, target_face_path, output_path, progress_callback=None):
    """处理整个视频换脸过程"""
    # 读取目标人脸
    target_face_img = cv2.imread(target_face_path)
    target_faces = app_face.get(target_face_img)
    if len(target_faces) == 0:
        raise Exception("在目标图片中未检测到人脸")
    target_face = target_faces[0]

    # 创建临时目录
    with tempfile.TemporaryDirectory() as temp_dir:
        frames_dir = os.path.join(temp_dir, 'frames')
        swapped_dir = os.path.join(temp_dir, 'swapped')

        # 提取视频帧
        total_frames, fps = extract_frames(video_path, frames_dir)

        # 创建输出目录
        os.makedirs(swapped_dir)

        # 处理每一帧
        for i in range(total_frames):
            frame_path = os.path.join(frames_dir, f"frame_{i:06d}.jpg")
            frame = cv2.imread(frame_path)

            # 人脸替换
            swapped_frame = swap_face_in_frame(frame, target_face, app_face, swapper)

            # 保存处理后的帧
            output_frame_path = os.path.join(swapped_dir, f"frame_{i:06d}.jpg")
            cv2.imwrite(output_frame_path, swapped_frame)

            # 进度更新
            if progress_callback:
                progress = (i + 1) / total_frames * 100
                progress_callback(progress)

        # 合成视频
        create_video_from_frames(swapped_dir, output_path, fps)

@app.route('/')
def index():
    """主页面"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    """处理文件上传和换脸请求"""
    try:
        # 检查文件
        if 'video' not in request.files or 'target_face' not in request.files:
            return jsonify({'success': False, 'error': '缺少文件'}), 400

        video_file = request.files['video']
        target_face_file = request.files['target_face']

        if video_file.filename == '' or target_face_file.filename == '':
            return jsonify({'success': False, 'error': '未选择文件'}), 400

        # 检查文件格式
        if not allowed_file(video_file.filename, ALLOWED_VIDEO_EXTENSIONS):
            return jsonify({'success': False, 'error': '不支持的视频格式'}), 400

        if not allowed_file(target_face_file.filename, ALLOWED_IMAGE_EXTENSIONS):
            return jsonify({'success': False, 'error': '不支持的图片格式'}), 400

        # 保存文件
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], video_file.filename)
        video_file.save(video_path)

        target_face_path = os.path.join(app.config['UPLOAD_FOLDER'], target_face_file.filename)
        target_face_file.save(target_face_path)

        # 生成输出文件名
        video_name, video_ext = os.path.splitext(video_file.filename)
        output_filename = f"{video_name}_swapped{video_ext}"
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)

        # 处理视频
        process_video(video_path, target_face_path, output_path)

        # 返回结果
        return jsonify({
            'success': True,
            'output_file': output_filename,
            'download_url': url_for('download', filename=output_filename)
        })

    except Exception as e:
        app.logger.error(f"处理请求时出错: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/download/<filename>')
def download(filename):
    """下载生成的视频"""
    return send_file(os.path.join(app.config['OUTPUT_FOLDER'], filename), as_attachment=True)

@app.route('/clear', methods=['POST'])
def clear_files():
    """清除上传和输出的文件"""
    try:
        for folder in [UPLOAD_FOLDER, OUTPUT_FOLDER]:
            if os.path.exists(folder):
                for filename in os.listdir(folder):
                    file_path = os.path.join(folder, filename)
                    try:
                        if os.path.isfile(file_path) or os.path.islink(file_path):
                            os.unlink(file_path)
                        elif os.path.isdir(file_path):
                            shutil.rmtree(file_path)
                    except Exception as e:
                        print(f"无法删除 {file_path}: {e}")

        return jsonify({'success': True, 'message': '文件已清除'})
    except Exception as e:
        app.logger.error(f"清除文件时出错: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
