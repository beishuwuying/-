clc; clear; close all;

% 不同类别的测试样本数量
classes = {'screw','bottle','grid','pill','cable'};
numTest = [160 83 78 167 150];

figure;
bar(numTest);
set(gca,'XTickLabel',classes,'FontSize',11);
ylabel('测试样本数量');
xlabel('产品类别');
title('不同工业产品类别测试样本数量分布');
grid on;

% 在柱子上标注具体数值
for i = 1:numel(numTest)
    text(i, numTest(i)+3, num2str(numTest(i)), ...
        'HorizontalAlignment','center','FontSize',10);
end

% 保存图片（直接用于论文）
saveas(gcf,'test_samples_distribution.png');
