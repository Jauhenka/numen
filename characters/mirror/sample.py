from pathlib import Path

from numen.mirror_sample import main

SCENE = (
    "Меня зовут Маша",
    "/cat",
    "Повтори загадку",
    "Эхо",
    "Меня зовут Маша",
    "Меня зовут Миша",
    "Тень",
    "Меня зовут Алиса",
    "Мороз",
    "Меня зовут Леонид",
    "Останемся стоять",
    "Меня зовут Евген",
    "Параша не хлебница",
)


if __name__ == "__main__":
    main(Path(__file__).parent, SCENE)
