# # import torch
# # import torch.nn.functional as F
# # from torchvision import transforms
# # from PIL import Image
# # import timm

# # class ImageDeepfakeDetector:
# #     def __init__(self):
# #         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# #         # Create Xception model
# #         self.model = timm.create_model(
# #             "xception",
# #             pretrained=False,
# #             num_classes=2
# #         )

# #         # Load checkpoint
# #         weights_path = "models/ffpp_c23.pth"
# #         checkpoint = torch.load(weights_path, map_location=self.device)

# #         # ---- FIX STARTS HERE ----
# #         state_dict = checkpoint.get("state_dict", checkpoint)

# #         new_state_dict = {}
# #         for k, v in state_dict.items():
# #             if k.startswith("model."):
# #                 new_state_dict[k.replace("model.", "")] = v
# #             else:
# #                 new_state_dict[k] = v

# #         self.model.load_state_dict(new_state_dict, strict=False)
# #         # ---- FIX ENDS HERE ----

# #         self.model.to(self.device)
# #         self.model.eval()

# #         self.transform = transforms.Compose([
# #             transforms.Resize((299, 299)),
# #             transforms.ToTensor(),
# #             transforms.Normalize(
# #                 mean=[0.5, 0.5, 0.5],
# #                 std=[0.5, 0.5, 0.5]
# #             )
# #         ])

# #     def predict(self, image: Image.Image):
# #         image = image.convert("RGB")
# #         tensor = self.transform(image).unsqueeze(0).to(self.device)

# #         with torch.no_grad():
# #             outputs = self.model(tensor)
# #             probs = F.softmax(outputs, dim=1)

# #         real_prob = probs[0][0].item()
# #         fake_prob = probs[0][1].item()

# #         if fake_prob >= 0.75:
# #             verdict = "Likely Deepfake"
# #         elif fake_prob <= 0.25:
# #             verdict = "Likely Real"
# #         else:
# #             verdict = "Uncertain / Mixed"

# #         return {
# #             "fake_probability": round(fake_prob, 4),
# #             "real_probability": round(real_prob, 4),
# #             "verdict": verdict
# #         }
    
# #     def predict_frame(self, frame):
# #         from PIL import Image
# #         import cv2

# #         image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
# #         return self.predict(image)


