#!/usr/bin/env bash

set -e

cd web_app

if [ ! -d "node_modules" ]; then
  npm install
fi

npm run dev
