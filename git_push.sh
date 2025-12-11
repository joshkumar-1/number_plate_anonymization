#!/bin/bash
# One-line script to initialize git repo and push to GitHub
# Usage: ./git_push.sh YOUR_GITHUB_USERNAME
if [ -z "$1" ]; then
  echo "Usage: ./git_push.sh YOUR_GITHUB_USERNAME"
  exit 1
fi
USER="$1"
REPO_NAME="number_plate_anonymization"
URL="https://github.com/${USER}/${REPO_NAME}.git"
git init && git add . && git commit -m "Initial commit - Number Plate Anonymization" && git branch -M main && git remote add origin ${URL} && git push -u origin main
