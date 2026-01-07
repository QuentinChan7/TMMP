# TMMP

This is the source code for paper: Temporal Motif Message Passing Network for Dynamic Graph Representation Learning.


## Datasets and Preprocessing

Four datasets are used in TMMP, including wikipedia, reddit, enron, and uci (CollegeMsg).
These datasets and other more datasets can be be downloaded [here](https://zenodo.org/record/7213796#.Y1cO6y8r30o). 

Please download them and put them in ```DG_data``` folder. 

We can run ```preprocess_data/preprocess_data.py``` for pre-processing the datasets.
For example, to preprocess the *Wikipedia* dataset, we can run the following commands:
```{bash}
cd preprocess_data/
python preprocess_data.py  --dataset_name wikipedia
```

We can run ```preprocess_motif.py``` for pre-processing the datasets to count the occurence of temporal motifs. Or you can directly run the code of TMMP and count the occurence of temporal motifs when training. Notice that you must count agagin when the ```max_input_sequence_length``` changes.
```{bash}
python preprocess_motif.py --dataset_name uci --max_input_sequence_length 32 --start_epoch 0 --end_epoch 50 --num_runs 5
```

## Environments

[PyTorch](https://pytorch.org/),
[numpy](https://github.com/numpy/numpy),
[pandas](https://github.com/pandas-dev/pandas), and
[tqdm](https://github.com/tqdm/tqdm)

## Executing Scripts

### Scripts for Dynamic Link Prediction
#### Model Training
* Example of training *TMMP* on *UCI* dataset:
```{bash}
python train_link_prediction.py --dataset_name uci --model_name TMMP --num_tmmp_layers 1 --hidden_num 4 --max_input_sequence_length 32 --patience 10 --num_runs 5 --suffix hello
```

#### Model Evaluation
* Example of evaluating *TMMP* on *UCI* dataset:
```{bash}
python evaluate_link_prediction.py --dataset_name uci --model_name TMMP --num_tmmp_layers 1 --hidden_num 4 --max_input_sequence_length 32 --num_runs 5 --suffix hello
```





