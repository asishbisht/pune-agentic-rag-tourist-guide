from src.tools.weather import get_weather

print("Testing real OpenWeather connection...")

result = get_weather.invoke({"city": "Pune"})

print("\nWeather result:")
print(result)