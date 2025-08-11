function captureImage() {
    const videoFeed = document.getElementById('video-feed');
    const canvas = document.createElement('canvas');
    canvas.width = videoFeed.width;
    canvas.height = videoFeed.height;
    canvas.getContext('2d').drawImage(videoFeed, 0, 0, canvas.width, canvas.height);
    const imageData = canvas.toDataURL('image/jpeg');
    
    const form = document.createElement('form');
    form.method = 'POST';
    form.action = '/predict';
    const input = document.createElement('input');
    input.type = 'hidden';
    input.name = 'image_data';
    input.value = imageData;
    form.appendChild(input);
    document.body.appendChild(form);
    form.submit();
}