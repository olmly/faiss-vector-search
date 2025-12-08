# # 基础镜像：Python 3.9（Faiss 对 Python 版本兼容性较好）
# FROM python:3.9-slim

# # 设置工作目录
# WORKDIR /app

# # 复制依赖文件并安装
# COPY requirements.txt .
# RUN pip install --no-cache-dir -r requirements.txt

# # 复制应用代码
# COPY . . 
# # 关键：将本地的 vector.txt 复制到容器中


# # 容器启动时执行 app.py
# CMD ["python", "search.py"]


FROM python:3.9-slim

# 设置工作目录
WORKDIR /app

# 1. 设置pip超时和重试参数
ENV PIP_DEFAULT_TIMEOUT=100 \
    PIP_RETRIES=10

# 2. 设置pip使用国内镜像
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    && pip config set global.trusted-host pypi.tuna.tsinghua.edu.cn

# 复制依赖文件并安装
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制应用代码
COPY . .

# 容器启动时执行程序
CMD ["python", "search.py"]