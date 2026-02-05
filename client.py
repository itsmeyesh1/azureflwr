import flwr as fl
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import SimpleNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Local dataset (simulating private device data)
def load_data():
    transform = transforms.Compose([transforms.ToTensor()])
    dataset = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform,
    )
    return DataLoader(dataset, batch_size=32, shuffle=True)

train_loader = load_data()
model = SimpleNet().to(DEVICE)
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

def train(epochs=1):
    model.train()
    for _ in range(epochs):
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

def get_parameters():
    return [val.cpu().numpy() for val in model.state_dict().values()]

def set_parameters(parameters):
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = {k: torch.tensor(v) for k, v in params_dict}
    model.load_state_dict(state_dict, strict=True)

class FLClient(fl.client.NumPyClient):
    def get_parameters(self, config):
        return get_parameters()

    def fit(self, parameters, config):
        set_parameters(parameters)
        train(epochs=1)
        return get_parameters(), len(train_loader.dataset), {}

    def evaluate(self, parameters, config):
        set_parameters(parameters)
        return 0.0, len(train_loader.dataset), {}

fl.client.start_numpy_client(
    server_address="localhost:8080",
    client=FLClient(),
)
