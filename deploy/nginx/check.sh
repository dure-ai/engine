#!/bin/sh
# Checks dure-mem.conf in a throwaway nginx container, laid out as the operator doc asks: the template in conf.d and
# the image's default site removed. First the syntax, with `nginx -t`. Then one request through the running proxy,
# with an X-Request-Id of the client's choosing, to an upstream that keeps what it was sent: the upstream must get
# nginx's own id, 32 hex characters, not the client's, and the access log line must end with the same id.
# Needs docker and openssl. The certificate is a self-signed one made for the check and deleted afterwards.
set -eu

NGINX_IMAGE="${NGINX_IMAGE:-nginx:1.28-alpine}"
here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

openssl req -x509 -newkey rsa:2048 -nodes -days 1 -subj "/CN=mem.example.com" \
    -keyout "$work/privkey.pem" -out "$work/fullchain.pem" 2>/dev/null

docker run --rm \
    -v "$here/dure-mem.conf:/etc/nginx/conf.d/dure-mem.conf:ro" \
    -v "$work:/etc/nginx/tls/mem.example.com:ro" \
    "$NGINX_IMAGE" sh -eu -c '
        rm /etc/nginx/conf.d/default.conf
        nginx -t
        # The stand-in for the engine: it answers one request and keeps the request it got.
        printf "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n" | nc -l -p 8000 > /tmp/upstream_got &
        nginx
        curl --silent --show-error --insecure --max-time 10 --output /dev/null \
            --resolve mem.example.com:443:127.0.0.1 --header "X-Request-Id: chosen-by-the-client" \
            https://mem.example.com/healthz
        wait
        sent="$(tr -d "\r" < /tmp/upstream_got | sed -n "s/^X-Request-Id: //p")"
        logged="$(tail -n 1 /var/log/nginx/dure-mem.access.log | sed "s/.* //")"
        if ! printf "%s\n" "$sent" | grep -Eqx "[0-9a-f]{32}" || [ "$sent" != "$logged" ]; then
            echo "request id check failed: the upstream got \"$sent\", the access log has \"$logged\"" >&2
            exit 1
        fi
        echo "request id check passed: the upstream got the id of the access log line, not the one the client sent"
    '
