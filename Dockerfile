FROM python:3.11-slim

RUN apt-get update && apt-get install -y libgomp1

WORKDIR /code

COPY ./app /code/app

RUN pip install --no-cache-dir --upgrade -r /code/app/requirements.txt

ENV PYTHONPATH=/code

EXPOSE 8000

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]