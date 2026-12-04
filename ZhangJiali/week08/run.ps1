$python = 'E:\Anaconda3\envs\BDpy312\python.exe'
$model = 'F:\BaiduNetdiskDownload\BDCourse\week4-语言模型\bert-base-chinese'

& $python train.py --mode bi --model_path $model
& $python train.py --mode cross --model_path $model
