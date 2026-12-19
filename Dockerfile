FROM docker.io/clickhouse/clickhouse-server:26.10.9.12

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip3 install --no-cache-dir -r /app/requirements.txt

COPY config/clickhouse.xml /etc/clickhouse-server/config.d/benchmark.xml
# ./db mounts the current scripts/ and sql/ over these copies, so code changes need no rebuild
COPY sql /app/sql
COPY scripts /app/scripts
# ~/ADB is mounted read-only at /adb; ClickHouse reads train.csv through user_files/adb
RUN mkdir -p /srv/user_files && ln -s /adb /srv/user_files/adb && chown -R clickhouse:clickhouse /srv/user_files

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/scripts \
    CLICKHOUSE_SKIP_USER_SETUP=1
