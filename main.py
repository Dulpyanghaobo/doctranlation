# main.py
import torch
import cv2
import numpy as np
from PIL import Image
import io
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import StreamingResponse
import warnings

# 导入你项目中的模型定义和函数
# 确保这些 .py 文件和 main.py 在同一个目录下
from seg import U2NETP
from GeoTr import GeoTr
from IllTr import IllTr
from inference_ill import rec_ill
from inference import GeoTr_Seg, reload_model, reload_segmodel

warnings.filterwarnings('ignore')

# --- 1. 定义全局变量和加载模型 ---
# 在服务器启动时只加载一次模型，避免重复加载
# 使用CPU，因为我们稍后会在Dockerfile中处理GPU环境
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"INFO: Using device: {DEVICE}")

# 定义模型路径
SEG_PATH = './model_pretrained/seg.pth'
GEOTR_PATH = './model_pretrained/geotr.pth'
ILLTR_PATH = './model_pretrained/illtr.pth'

# 实例化并加载模型
print("INFO: Loading models...")
GEO_MODEL = GeoTr_Seg()
reload_segmodel(GEO_MODEL.msk, SEG_PATH)
reload_model(GEO_MODEL.GeoTr, GEOTR_PATH)
GEO_MODEL.to(DEVICE)
GEO_MODEL.eval()

ILL_MODEL = IllTr()
reload_model(ILL_MODEL, ILLTR_PATH)
ILL_MODEL.to(DEVICE)
ILL_MODEL.eval()
print("INFO: Models loaded successfully.")

# --- 2. 创建 FastAPI 应用 ---
app = FastAPI(title="Document Rectification API")

# --- 3. 编写核心处理函数 ---
def process_image(image_bytes: bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    im_ori = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    im_ori_rgb = cv2.cvtColor(im_ori, cv2.COLOR_BGR2RGB)
    
    h, w, _ = im_ori.shape
    im = cv2.resize(im_ori_rgb / 255., (288, 288), interpolation=cv2.INTER_AREA)
    im = torch.from_numpy(im.transpose(2, 0, 1)).float().unsqueeze(0)
    
    with torch.no_grad():
        bm = GEO_MODEL(im.to(DEVICE))
        bm = bm.cpu()
        bm0 = cv2.resize(bm[0, 0].numpy(), (w, h))
        bm1 = cv2.resize(bm[0, 1].numpy(), (w, h))
        lbl = torch.from_numpy(np.stack([bm0, bm1], axis=2)).unsqueeze(0)
        
        out = torch.nn.functional.grid_sample(
            torch.from_numpy(im_ori_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.,
            lbl,
            align_corners=True
        )
        
        img_geo_rgb = (out[0] * 255).permute(1, 2, 0).numpy().astype(np.uint8)
        
        # 光照校正 (可选)
        ill_savep = "./temp_output.png" # 临时路径
        final_image_bgr = rec_ill(ILL_MODEL, img_geo_rgb, saveRecPath=ill_savep, device=DEVICE)
    
    return final_image_bgr

# --- 4. 定义 API 端点 ---
@app.post("/rectify/")
async def rectify_endpoint(file: UploadFile = File(...)):
    image_bytes = await file.read()
    processed_image = process_image(image_bytes)
    
    is_success, buffer = cv2.imencode(".png", processed_image)
    if not is_success:
        return {"error": "Failed to encode image"}, 500
        
    return StreamingResponse(io.BytesIO(buffer.tobytes()), media_type="image/png")