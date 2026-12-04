# Ветка и публикация образов

Проект размещается в корне ветки HW2-Kubernetes-Deployment репозитория lukerll/MLops-HW.

## Отправка файлов

Сохраните архив в Загрузки и выполните команды ниже. Папка MLops-HW-HM2 должна быть новой, чтобы не затронуть существующую рабочую копию.

```bash
cd ~/Downloads
unzip HM2-submission.zip
git clone --branch HW2-Kubernetes-Deployment --single-branch https://github.com/lukerll/MLops-HW.git MLops-HW-HM2
cd MLops-HW-HM2
git rm -r --ignore-unmatch .
rsync -av ../HM2-submission/ ./
git add .
git diff --cached --stat
git commit -m "ДЗ2: запуск сервиса в Kubernetes и результаты проверки"
git push origin HW2-Kubernetes-Deployment
```

Команда git rm подготавливает замену файлов только в новой копии, первая ветка остается без изменений. После отправки ветки в Actions запустятся тесты, сборка и проверка запросов.

## Публикация

Метка версии запускает сборку и публикацию обоих образов для AMD64 и ARM64:

```bash
git tag hw2-release-v2.0.0
git push origin hw2-release-v2.0.0
```

Запуск называется HW2 multiarch release. Он публикует ghcr.io/lukerll/mlops-hw:v2.0.0 и ghcr.io/lukerll/mlops-hw:v2.0.1 через служебный токен GitHub Actions.

Если проверка скачивания завершилась ошибкой из-за закрытого пакета, откройте Packages → mlops-hw → Package settings, установите публичную видимость и повторите неуспешный запуск Actions. Репозиторий может оставаться закрытым.

При ошибке записи проверьте доступ репозитория к пакету в Manage Actions access. Описание настроек находится в [документации GitHub](https://docs.github.com/en/packages/learn-github-packages/configuring-a-packages-access-control-and-visibility).

Для публикации с компьютера при настроенном входе Docker в GHCR доступна команда:

```bash
PUBLISH_HW2=yes bash scripts/publish_hw2.sh
```

## Проверка скачивания

Команды проверяют доступ к обеим версиям без сохраненных данных входа:

```bash
cfg=$(mktemp -d)
for version in v2.0.0 v2.0.1; do
  for platform in linux/amd64 linux/arm64; do
    docker --config "$cfg" pull --platform "$platform" "ghcr.io/lukerll/mlops-hw:$version"
  done
done
```

После успешной загрузки запустите проверку опубликованных образов из README.md в новом namespace.
