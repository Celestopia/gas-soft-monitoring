# Generate preprocessed data
python main.py --preprocess

# Test neural network regressors
python main.py --train-regressor --model-name cnn_lstm --experiment-name cnn_lstm_regressor
python main.py --train-regressor --model-name linear --experiment-name linear_regressor
python main.py --train-regressor --model-name cnn --experiment-name cnn_regressor
python main.py --train-regressor --model-name lstm --experiment-name lstm_regressor
python main.py --train-regressor --model-name mlp --experiment-name mlp_regressor
python main.py --train-regressor --model-name tcn --experiment-name tcn_regressor

# Test neural network classifiers
for w in 1 3 5 8 10 12 15 18 20; do
  python main.py \
    --train-classifier \
    --model-name cnn_lstm \
    --set training.classification.loss.auto_pos_weight=false \
    --set "training.classification.loss.pos_weight=${w}" \
    --experiment-name "cnn_lstm_classifier_posw_${w}"
done

# Test extensions
python main.py --train-regressor --model-name cnn_lstm --experiment-name gaussian_weighted_loss --extension gaussian_weighted_loss
python main.py --train-regressor --model-name cnn_lstm --experiment-name quantile_regression --extension quantile_regression
python main.py --train-regressor --model-name cnn_lstm --experiment-name bayesian_uncertainty --extension bayesian_uncertainty
python main.py --train-regressor --model-name cnn_lstm --experiment-name ensemble_uncertainty --extension ensemble_uncertainty
