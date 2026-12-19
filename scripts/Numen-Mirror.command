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
        print 'По очереди скажите «Я Евген» или «Меня зовут Лёня».'
        print 'Дождитесь конца реплики. Говорите без кнопки. «Повтори загадку» вернёт вопрос.'
        print 'Если зеркало ослышалось, введите реплику в этом окне и нажмите Enter.'
        print 'F — полный экран, C — субтитры. В терминале /camera-off выключает камеру, Ctrl-C завершает игру.'
        print 'Будут включены камера и микрофон. Зеркало может узнавать вернувшихся гостей и называть их вслух.'
        print 'Сравнение лиц идёт на этом Mac. Образцы хранятся в памяти до отключения камеры или выхода.'
        print 'Для узнавания каждый представляется один в кадре. Дождитесь приветствия, прежде чем говорить.'
        read -r 'answer?Если все согласны на узнавание, введите да. Enter — без узнавания, q — выход. ' || exit 1
        args=(--input voice --speed 0.96 --voice-mode half --endpoint-ms 750 --camera on --objects --present head --open-screen --port 0)
        case "${answer:l}" in
            да|yes) args+=(--consented-session-faces) ;;
            "") ;;
            *) exit 0 ;;
        esac
        ;;
    *) print 'Numen-Mirror.command [--rehearse]'; exit 2 ;;
esac
print 'Пробуждаю зеркало… Загружаю локальную модель.'
source scripts/local-model.zsh || exit 1
.venv/bin/numen run --character characters/mirror --profile local --model qwen4 --base-url "$url/v1" "${args[@]}"
