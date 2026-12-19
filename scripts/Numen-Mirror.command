#!/bin/zsh -f
cd "${0:A:h:h}" || exit 1
umask 077
printf '\033]0;Numen · Зеркало на стене\007'
print 'Зеркало на стене · Тридевятое царство'
case "${1:-}" in
    --rehearse)
        print 'Репетиция без камеры и микрофона. Вводите реплики по одной. /quit завершает игру.'
        args=(--input text)
        ;;
    "")
        print 'Оба гостя могут быть в кадре. По очереди скажите «Я Евген» или «Меня зовут Лёня».'
        print 'Дождитесь конца реплики. Говорите без кнопки. «Повтори загадку» вернёт вопрос.'
        print 'Если зеркало ослышалось, введите реплику в этом окне и нажмите Enter.'
        print 'F — полный экран, C — субтитры. В терминале /camera-off выключает камеру, Ctrl-C завершает игру.'
        print 'Будут включены камера и микрофон. Сопоставление лиц и запись игры выключены.'
        read -r 'answer?Нажмите Enter для запуска или введите q для выхода. ' || exit 1
        [[ -z "$answer" ]] || exit 0
        args=(--input voice --speed 0.96 --voice-mode half --endpoint-ms 750 --camera on --objects --present head --open-screen --port 0)
        ;;
    *) print 'Numen-Mirror.command [--rehearse]'; exit 2 ;;
esac
print 'Пробуждаю зеркало… Загружаю локальную модель.'
source scripts/local-model.zsh || exit 1
.venv/bin/numen run --character characters/mirror --profile local --model qwen4 --base-url "$url/v1" "${args[@]}"
