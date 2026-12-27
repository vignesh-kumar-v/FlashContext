FROM node:20-alpine AS builder

WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

COPY . .

ARG VITE_API_HTTP=/api
ARG VITE_API_WS=/ws
ENV VITE_API_HTTP=${VITE_API_HTTP}
ENV VITE_API_WS=${VITE_API_WS}

RUN npm run build

FROM nginx:alpine

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /app/dist /usr/share/nginx/html

EXPOSE 80
