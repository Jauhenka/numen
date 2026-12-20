#!/bin/zsh -f
cd "${0:A:h:h}" || exit 1
umask 077
printf '\033]0;Numen · Зеркало на стене\007'
print 'Зеркало на стене · Тридевятое царство'
inspector=()
if [[ "${1:-}" == --inspect ]]; then
    inspector=(--open-inspector)
    shift
fi
case "${1:-}" in
    --rehearse)
        print 'Репетиция без камеры и микрофона. Вводите реплики по одной. /quit завершает игру.'
        args=(--input text)
        ;;
    ""|--no-recognition)
        print 'Представьтесь по очереди. Например, «Я Евген», «Меня зовут Лёня» или «Меня зовут Алиса».'
        print 'Дождитесь конца реплики. Говорите без кнопки. «Повтори загадку» вернёт вопрос.'
        print 'Если зеркало ослышалось, введите реплику в этом окне и нажмите Enter.'
        print 'F — полный экран, C — субтитры. В терминале /camera-off выключает камеру, Ctrl-C завершает игру.'
        print 'Будут включены камера и микрофон.'
        args=(--input voice --speed 0.96 --voice-mode half --endpoint-ms 750 --camera on --objects --present head --open-screen --port 0)
        if [[ "${1:-}" != --no-recognition ]]; then
            args+=(--consented-session-faces)
            print 'Зеркало узнаёт гостей до отключения камеры или выхода. Представьтесь по одному в кадре после приветствия.'
        fi
        ;;
    *) print 'Numen-Mirror.command [--inspect] [--rehearse | --no-recognition]'; exit 2 ;;
esac
print 'Пробуждаю зеркало… Загружаю локальную модель.'
source scripts/local-model.zsh || exit 1
.venv/bin/numen run --character characters/mirror --profile local --model qwen4 --base-url "$url/v1" "${args[@]}" "${inspector[@]}"
