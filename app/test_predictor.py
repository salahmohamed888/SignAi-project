from predict import SignPredictor

predictor = SignPredictor()

print("Stacking model loaded successfully!")
print("Classes:", predictor.model.classes_)

predictor.close()