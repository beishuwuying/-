clc; clear; close all;

% ===== 训练样本数量（示意）=====
trainNum = [20 40 60 80 100];

% ===== 对应分类准确率（示意）=====
accuracy = [0.72 0.78 0.83 0.86 0.88];

figure;
plot(trainNum, accuracy, '-o', 'LineWidth', 2);
grid on;

xlabel('训练样本数量');
ylabel('分类准确率');
title('分类准确率随训练样本数量变化曲线（示意）');

ylim([0.7 0.9]);

% 保存图片
saveas(gcf, 'accuracy_vs_train_samples.png');
