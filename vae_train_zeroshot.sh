#!/bin/bash
#SBATCH --job-name=train_vae_zeroshot_2  # 作业名称
#SBATCH --output=/work/home/cryoem666/xyf/temp/pycharm/scDiffusion/log/train_vae_zeroshot_2.out  # 输出文件
#SBATCH --error=/work/home/cryoem666/xyf/temp/pycharm/scDiffusion/log/train_vae_zeroshot_2.err   # 错误输出文件
#SBATCH --ntasks=1                        # 总任务数量
#SBATCH --cpus-per-task=12                 # 每个任务的CPU核数
#SBATCH --gres=gpu:1                      # 申请 4 个 GPU
#SBATCH --mem=50G                         # 分配的内存
#SBATCH --time=10-00:00:00                # 最长运行时间，格式为 HH:MM:SS
#SBATCH --partition=normal                # 使用的分区（指定为 normal）
#SBATCH --nodelist=g01n16               # 指定节点为 g01n01

# 加载 CUDA 11.8 模块
module load cuda11.8

# 激活你的 Conda 虚拟环境
source activate my_state
# 切换到工作目录
cd /work/home/cryoem666/xyf/temp/pycharm/Squidiff/VAE

datasets=(
    #"hepg2"
    #"k562"
    "rpe1"
    "jurkat"
)

for ds in "${datasets[@]}"; do
    echo "Processing dataset: $ds"
    cd VAE 
    python VAE_train.py --data_dir "/work/home/cryoem666/xyf/temp/pycharm/scDiffusion/data/${ds}_zeroshot.h5ad" --num_genes 2000 --save_dir "../output/checkpoint/AE/state_zeroshot_VAE_"$ds --max_steps 200000
    echo "Training Autoencoder for $ds done"
done 