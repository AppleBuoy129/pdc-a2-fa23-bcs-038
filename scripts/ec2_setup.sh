#!/usr/bin/env bash
# One-time setup of the cloud VM (AWS EC2, Ubuntu 24.04 LTS, t3.medium = 4 GB RAM or bigger, 30 GB disk).
# Security group: inbound 22 (you), 8080 (Jenkins + GitHub webhook), 8000 (the app).
# Run:  bash ec2_setup.sh
set -euxo pipefail
sudo apt-get update
sudo apt-get install -y ca-certificates curl wget git fontconfig openjdk-17-jre docker.io python3 python3-venv python3-pip

# 2 GB swap: Docker builds + PyTorch import are memory hungry
if ! swapon --show | grep -q swapfile; then
  sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi

sudo systemctl enable --now docker

# Jenkins LTS (if apt complains about the signing key, copy the current commands from https://www.jenkins.io/doc/book/installing/linux/)
sudo mkdir -p /etc/apt/keyrings
sudo wget -O /etc/apt/keyrings/jenkins-keyring.asc https://pkg.jenkins.io/debian-stable/jenkins.io-2023.key
echo "deb [signed-by=/etc/apt/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" | sudo tee /etc/apt/sources.list.d/jenkins.list
sudo apt-get update
sudo apt-get install -y jenkins
sudo usermod -aG docker jenkins          # the job runs docker build/push/run
sudo usermod -aG docker "$USER"          # so you can run docker without sudo after logging in again
sudo systemctl enable --now jenkins
sudo systemctl restart jenkins

echo "Jenkins initial admin password:"
sudo cat /var/lib/jenkins/secrets/initialAdminPassword
echo "Open http://<public-ip>:8080  ->  install suggested plugins (+ GitHub plugin)."
