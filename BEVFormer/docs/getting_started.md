# Prerequisites

**Please ensure you have prepared the environment and the nuScenes dataset.**

# Train and Test

Train ADMM_Diff with 4 GPUs 
```
cd ADMM_Diff/projects/admmdiff
# 
./train.sh 4
```

Eval BEVDiffuser
```
cd BEVFormer/projects/admmdiff
./test.sh
```