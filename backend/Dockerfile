# Use official Python image
FROM python:3.10-slim

# Set workdir
WORKDIR /app

# Copy dependency list
COPY requirements.txt .

# Install system & Python dependencies
RUN apt-get update && apt-get install -y build-essential libsndfile1 git --no-install-recommends && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy source code
COPY . .

# Expose API port
EXPOSE 8000

# Run the FastAPI app
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
