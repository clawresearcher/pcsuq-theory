import pandas as pd
from sklearn.model_selection import train_test_split

# SNR calculation

DATA_DIR = '../PCS_UQ/experiments/data/regression'
datasets = [d for d in os.listdir(DATA_DIR) if d.startswith('data_')]

r2s = []
snrs = []
for dataset in datasets:
    print(dataset)

    X = pd.read_csv(os.path.join(DATA_DIR, dataset, 'X.csv'))
    y = pd.read_csv(os.path.join(DATA_DIR, dataset, 'y.csv'), header=None)
    X = X.to_numpy()
    y = y.to_numpy().flatten()
    # shuffle

    # Set half of dataset to train, half to test

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.5, random_state=42, shuffle=True
    )

    print(dataset, X.shape)
    model = RandomForestRegressor()
    # estimate SNR
    model.fit(X_train, y_train)
    yhat = model.predict(X_test)

    r2 = 1 - np.sum((yhat-y_test)**2) / np.sum((y_test-np.mean(y_test))**2)
    # print(r2)
    snr = np.var(y_test) / np.var(yhat-y_test)
    # print(snr)
    r2s.append(r2)
    snrs.append(snr)

# print table of datasets, r2s, and snrs
print('Dataset\tR2\tSNR')
for dataset, r2, snr in zip(datasets, r2s, snrs):
    print(f'{dataset}\t{r2:.3f}\t{snr:.3f}')
