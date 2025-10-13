import torch
import torchaudio
import soundfile as sf
import torch.nn.functional as F
from tqdm import tqdm
import os

INPUT_PATH = "audio_samples/test.wav"
OUTPUT_PATH = "output/test.wav"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# === Settings ===
# perturbation 세기
EPSILON = 0.003

# 반복 횟수
STEPS = 500

# 학습 방해 모델 surrogate model
N_MELS = 64


# === Load Data ===
# 데이터 로드
waveform, sample_rate = torchaudio.load(INPUT_PATH)
waveform = waveform.mean(0, keepdim=True)
waveform = waveform.to(DEVICE)

# Mel-spectrogram 변환
mel_spectrogram = torchaudio.transforms.MelSpectrogram(
    sample_rate=sample_rate,
    n_fft=1024,
    hop_length=512,
    n_mels=N_MELS
).to(DEVICE)


# === Define Model ===
# surrogate model 정의
class TinyCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(1, 8, 3, 1, 1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(8, 16, 3, 1, 1),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d((4, 4)),
            torch.nn.Flatten(),
            torch.nn.Linear(16 * 4 * 4, 10)
        )

    def forward(self, x):
        return self.net(x)
    
model = TinyCNN().to(DEVICE)
model.eval()


# === perturbation 최적화 ===
with torch.no_grad():
    base_mel = mel_spectrogram(waveform)


# Noise 초기화
delta = torch.zeros_like(waveform, requires_grad=True)
optimizer = torch.optim.Adam([delta], lr=1e-3)
target = torch.randint(0, 10, (1,)).to(DEVICE)

print("Starting optimization...")
for step in tqdm(range(STEPS)):
    x_adv = torch.clamp(waveform + delta, -1.0, 1.0)
    mel = mel_spectrogram(x_adv)
    mel = (mel - mel.mean()) / (mel.std() + 1e-5)
    
    out = model(mel.unsqueeze(0))
    loss = F.cross_entropy(out, target)
    
    loss = -loss
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    delta.data = torch.clamp(delta.data, -EPSILON, EPSILON)
    

# === Save Adversarial ===
adv_audio = torch.clamp(waveform + delta, -1.0, 1.0).cpu()
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
sf.write(OUTPUT_PATH, adv_audio.squeeze(0).detach().numpy(), sample_rate)
print(f"Adversarial audio saved to {OUTPUT_PATH}")

diff = (adv_audio - waveform.cpu()).abs().mean().item()
print(f"Mean absolute difference between original and adversarial audio: {diff:.6f}")