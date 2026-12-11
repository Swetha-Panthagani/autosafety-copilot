FROM python:3.13-slim
WORKDIR /ui
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py sse.py ./
RUN useradd --create-home uiuser
USER uiuser
ENV API_URL=http://api:8000
EXPOSE 8501
CMD ["sh", "-c", "streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --browser.gatherUsageStats=false"]
