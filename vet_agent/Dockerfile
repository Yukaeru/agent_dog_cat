# 軽量なPythonベースイメージを使用
FROM python:3.11-slim

# 作業ディレクトリの設定
WORKDIR /app

# 依存関係ファイルのコピーとインストール
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# プロジェクトのソースコードをすべてコピー
COPY . .

# Cloud Runが想定するポートを開放
EXPOSE 8080

# アプリケーションの実行コマンド
CMD ["streamlit", "run", "app.py", "--server.port=8080", "--server.address=0.0.0.0"]
