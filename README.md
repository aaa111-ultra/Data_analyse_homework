# 数据分析方法 · 四次实验
仅含源码，不含课程数据、教师答案、模型权重、虚拟环境及生成结果。请在各次作业目录下运行，使用单独的工作副本以免覆盖原输出。前三次使用 Python 3.12，基础依赖 numpy pandas scipy scikit-learn matplotlib。以下每行单独运行。

## 第一次作业
将 titanic_student_train_polluted.csv 与 titanic_student_test_polluted.csv 放在本章目录。
```
python 01_explore.py
python 02_clean.py
python 03_train.py
python 04_predict.py
```
输出 submit.txt；历史版本存档不随包分发。

## 第二次作业
同上两份数据；评估需要课程授权的 titanic_teacher_test_ground_truth.csv，放在本章目录，勿上传答案。
```
python src/prepare_data.py
python src/run_knn.py
python src/run_ann.py
python src/compare_models.py
```
## 第三次作业
解压课程包到 student_package，安装 torch torchvision transformers safetensors pillow。将 chenyaofo/pytorch-cifar-models 源码放入 work/repo，权重按 run_sharp.py 中 MODELS 的八个模型 保存为 work/weights/模型名.pt。将 aaraki/vit-base-patch16-224-in21k-finetuned-cifar10 模型及预处理配置放入 work/hf_models/vit_cifar10。创建 work/probs 和 work/figs 子目录。最后一步生成 work/submission_v3.csv；图表脚本中部分历史对照数值来自以前的记录，不是重新训练结果。
```
python work/run_cnn.py cifar10_repvgg_a0 cifar10_resnet56 cifar10_vgg16_bn cifar10_shufflenetv2_x2_0
python work/finetune.py --model cifar10_resnet20 --folds 5 --epochs 50
python work/finetune.py --model cifar10_resnet20 --folds 5 --epochs 50 --sharp 350
python work/run_sharp.py
python work/run_hf.py --repo work/hf_models/vit_cifar10 --sharp 0 --save hf_vit_b16
python work/run_hf.py --repo work/hf_models/vit_cifar10 --sharp 350 --no-tta --save hf_vit_b16_s350
python work/report2_charts.py
```
## 第四次作业
保留学生包原目录名，内含 train_x.npy、train_y.npy、test_x.npy 和 sample_submission.csv。最终预测仅需 NumPy，运行 python oil_final.py 生成 submission_final.csv。不要将输出或课程包提交到代码仓库。

可选训练脚本：oil.py 为初期模型；在本章目录执行 python boost/core.py 拟合参数模型，python boost/cv.py 重新做五折评估。训练使用 PyTorch 2.6.0 + CUDA 12.4，需要可用的 CUDA 设备；折内重新拟合不等于固定参数推理。

## 详版报告补充检验
从仓库根目录运行。脚本只在本地读取课程数据及前述中间产物，代码包本身不含这些文件。
- `python sensitivity.py`：仅需第四次训练数据和 NumPy；比较同一留出集上几种热状态简化方案。无需 GPU。
- `python fig.py`：在第四次五折评估生成 boost/oof.npy 后绘制逐小时误差。
- `python analysis_extra.py`：先完成四章流程，保留模型、预测及评估文件；打印第一章同折特征比较和袋外重建、第二章混淆矩阵、第三章融合对照及第四章残差诊断。依赖 NumPy、pandas、SciPy、scikit-learn、Matplotlib、Pillow。配图使用微软雅黑。
- 第三章历史 V1 使用指定的四个 CNN。请保持 work/probs 中只有本次运行的产物，避免旧缓存被通配符误读。
