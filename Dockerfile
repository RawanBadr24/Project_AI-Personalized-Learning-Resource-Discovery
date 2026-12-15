FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first for Docker layer caching
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application source folders and documentation
COPY core/ ./core/
COPY Agents/ ./Agents/
COPY infra/ ./infra/
COPY app.py main.py README.md ./

# Ensure data and outputs directories exist inside container
RUN mkdir -p /app/data /app/outputs

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]