# SiamSOLT

## 1. Environment setup
This code has been tested on Ubuntu 18.04, Python 3.7, Pytorch 1.10.0, CUDA 11.3.
Please install related libraries before running this code: 
```bash
pip install -r requirements.txt
```

## 2. Test

<table align="center">
    <tr>
        <td colspan="2" align=center> Dataset</td>
        <td align=center>SiamSOLT</td>
        <td align=center>Results/Model Link</td>
    </tr>
    <tr>
        <td rowspan="2" align=center>OTB100</td>
        <td>Success</td>
        <td>72.3</td>
        <td rowspan="2" align=center>
			<a href="https://drive.google.com/file/d/1TXjqUeUhBw1HPanAlQr91HKFLix9bFLb/view?usp=drive_link_">Google Driver</a>/<br>
			<a href="https://drive.google.com/file/d/18cuQZj0hcrgHkd3g5iHNsiFZsvsH1bR2/view?usp=drive_link_">Google Driver</a>
		</td>
    </tr>
    <tr>
        <td>Precision</td>
        <td>93.4</td>
    </tr>
    <tr>
        <td rowspan="2" align=center>UAV123</td>
        <td>Success</td>
        <td>68.6</td>
        <td rowspan="2" align=center>
			<a href="https://drive.google.com/file/d/1TXjqUeUhBw1HPanAlQr91HKFLix9bFLb/view?usp=drive_link_">Google Driver</a>/<br>
			<a href="https://drive.google.com/file/d/18cuQZj0hcrgHkd3g5iHNsiFZsvsH1bR2/view?usp=drive_link_">Google Driver</a>
		</td>
    </tr>
    <tr>
        <td>Precision</td>
        <td>89.7</td>
    </tr>
    <tr>
        <td rowspan="3" align=center>LaSOT</td>
        <td>Success</td>
        <td>69.0</td>
        <td rowspan="3" align=center>
			<a href="https://drive.google.com/file/d/1VYQqlg6iXJDDWnDTXNJxHBhSIdy1SQvD/view?usp=drive_link_">Google Driver</a>/<br>
			<a href="https://drive.google.com/file/d/1nJwSXbZ5lrx8Sc1DS9Jka-r69ajUE6ka/view?usp=drive_link_">Google Driver</a>
		</td>
    </tr>
    <tr>
        <td>Norm precision</td>
        <td>85.5</td>
    </tr>
    <tr>
        <td>Precision</td>
        <td>82.5</td>
    </tr>
    <tr>
        <td rowspan="3" align=center>LaSOT_ext</td>
        <td>Success</td>
        <td>49.7</td>
        <td rowspan="3" align=center>
			<a href="https://drive.google.com/file/d/1tLVz-axrwON9umj_2hzJCSvv29OP3Jxn/view?usp=drive_link_">Google Driver</a>/<br>
			<a href="https://drive.google.com/file/d/1NyB4OGQOdWCYS8QiZN8EZ4kNkG7CQ6pB/view?usp=drive_link_">Google Driver</a>
		</td>
    </tr>
    <tr>
        <td>Norm precision</td>
        <td>62.0</td>
    </tr>
    <tr>
        <td>Precision</td>
        <td>64.1</td>
    </tr>
    <tr>
        <td rowspan="3" align=center>GOT10k</td>
        <td>AO</td>
        <td>75.0</td>
        <td rowspan="3" align=center>
			<a href="https://drive.google.com/file/d/1nf_4iC2Z9ho4Nl3c1WHdda6dJPCVsknm/view?usp=drive_link_">Google Driver</a>/<br>
			<a href="https://drive.google.com/file/d/1aj0PprJcpSlZzhO0NbNtNZYbaYhLQt8F/view?usp=drive_link_">Google Driver</a>
		</td>
    </tr>
    <tr>
        <td>SR0.5</td>
        <td>85.5</td>
    </tr>
    <tr>
        <td>SR0.75</td>
        <td>64.8</td>
    </tr>
    <tr>
        <td rowspan="3" align=center>NFS</td>
        <td>Success</td>
        <td>68.7</td>
        <td rowspan="3" align=center>
			<a href="https://drive.google.com/file/d/1k42acqvHyWcFTk3XKOTHLco1_YIkTOre/view?usp=drive_link_">Google Driver</a>/<br>
			<a href="https://drive.google.com/file/d/1E8GhnCM667ajv4WUh8VBONtkzsgKLkrb/view?usp=drive_link_">Google Driver</a>
		</td>
    </tr>
    <tr>
        <td>precision</td>
        <td>84.5</td>
    </tr>
    <tr>
        <td>Precision</td>
        <td>69.8</td>
    </tr>
</table>


```bash 
python testTracker.py \    
        --config ../experiments/SiamSOLT/config.yaml \
	--dataset UAV123 \                                 # LaSOT, NFS240, OTB100
	--snapshot "Your_path"/snapshot/MODEL.pth       # tracker_name
```
The testing result will be saved in the `results/"dataset_name"/"model" ` directory.

## 3. Outlook
<p align="left">
  <img width="45%" src="demo/01.jpg" alt="Framework"/>
</p>
This is framework of our tracker.
<p align="left">
  <img width="45%" src="demo/02.jpg" alt="Framework"/>
</p>
The picture is part of results on UAV123 , OTB100, NFS240 and LaSOT respectively. The green box is GT, the yellow box is our tracker, the pink box is SiamGAT, the light blue box is AiA tracker and the purple box is OSTrack.



## 4. Train

### Prepare training datasets

Download the datasets：
* [VID](http://image-net.org/challenges/LSVRC/2017/)
* [DET](http://image-net.org/challenges/LSVRC/2017/)
* [GOT-10K](http://got-10k.aitestunion.com/downloads)
* [LaSOT](https://cis.temple.edu/lasot/)
* [TrackingNet](https://tracking-net.org/#downloads)
* [WebUAV-3M](https://github.com/983632847/WebUAV-3M)

**Note:** `training_dataset/dataset_name/readme.md` has listed detailed operations about how to generate training datasets.

### Download pretrained backbone
Download pretrained backbone from [link](https://download.pytorch.org/models/inception_v3_google-1a9a5a14.pth) and put them into `pretrained_models` directory.

### Train a model
To train the SiamGAT model, run `train_script.py` with the desired configs:

```bash
cd tools
python train_script.py
```

## 5. Evaluation
We provide the tracking results of [NFS240](https://drive.google.com/file/d/1k42acqvHyWcFTk3XKOTHLco1_YIkTOre/view?usp=drive_link), [GOT-10k](https://drive.google.com/file/d/1nf_4iC2Z9ho4Nl3c1WHdda6dJPCVsknm/view?usp=drive_link), [LaSOT](https://drive.google.com/file/d/1VYQqlg6iXJDDWnDTXNJxHBhSIdy1SQvD/view?usp=drive_link), [LaSOT_ext](https://drive.google.com/file/d/1tLVz-axrwON9umj_2hzJCSvv29OP3Jxn/view?usp=drive_link), [OTB100](https://drive.google.com/file/d/1TXjqUeUhBw1HPanAlQr91HKFLix9bFLb/view?usp=drive_link) and [UAV123](https://drive.google.com/file/d/1vpwCbDvS7am-yf-zlTMFrmROt9JkYMBq/view?usp=drive_link) in Google driver. If you want to evaluate the tracker on OTB100, UAV123 and LaSOT, please put those results into  `results` directory. Evaluate GOT-10k on [Server](http://got-10k.aitestunion.com/).
```
python eval.py 	                          \
	--tracker_path ./results          \ # result path
	--dataset UAV123                  \ # dataset_name
	--tracker_prefix 'otb_model'   # tracker_name
```

## 6. Evaluation
We provide the tracking [results](https://drive.google.com/file/d/1iifBJlEtTBA9Mh4B2WhZnN4G5CcnGEcB/view?usp=drive_link) of NFS30, NFS240, LaSOT, OTB100 and UAV123  on google drive. If you want to evaluate the tracker on OTB100, UAV123, NFS30, NFS240 and LaSOT, please put those results into  `results/"dataset_name"` directory.  

```
python eval.py 	                          \
	--tracker_path ./results          \ # result path
	--dataset UAV123                  \ # dataset_name
	--tracker_prefix 'bike1'   # tracker_name \sequence name
```

## 7. Acknowledgement
The code is implemented based on [SiamGAT](https://git.io/SiamGAT) and [SiamSGA](https://github.com/Soon-ki/SiamSGA). We would like to express our sincere thanks to the contributors.

