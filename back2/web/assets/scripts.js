// Отображение выбранных файлов
fileInput.addEventListener('change', () => {
    if (!fileInput.files || fileInput.files.length === 0) {
        filePill.textContent = 'Файлы не выбраны';
        return;
    }
    if (fileInput.files.length === 1) {
        filePill.textContent = fileInput.files[0].name;
    } else {
        filePill.textContent = `Выбрано файлов: ${fileInput.files.length}`;
    }
});

// AJAX‑отправка формы
form.addEventListener('submit', async(e) => {
    e.preventDefault();
    statusText.textContent = 'Отправляем файлы на анализ...';
    statusText.className = 'status';
    submitBtn.disabled = true;
    submitLabel.textContent = 'Анализ...';

    const formData = new FormData(form);
    // добавляем файлы вручную, если нужно имя поля другое на бэке
    if (fileInput.files.length) {
        for (let i = 0; i < fileInput.files.length; i++) {
            formData.append('files', fileInput.files[i]);
        }
    }

    try {
        const resp = await fetch('/api/analyze', {
            method: 'POST',
            body: formData,
        });

        if (!resp.ok) {
            throw new Error('Ошибка сервера: ' + resp.status);
        }

        const data = await resp.json();
        // ожидаем, что бэкенд вернёт { "result": "текст ответа..." }
        responseBox.textContent = data.result || 'Ответ получен, но формат неизвестен.';
        statusText.textContent = 'Анализ выполнен.';
        statusText.className = 'status success';
    } catch (err) {
        console.error(err);
        statusText.textContent = 'Не удалось выполнить анализ. Попробуйте ещё раз.';
        statusText.className = 'status error';
    } finally {
        submitBtn.disabled = false;
        submitLabel.textContent = 'Отправить на анализ';
    }
});
