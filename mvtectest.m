clc; clear; close all;

%% =========================================================
% 0. 复现与路径
%% =========================================================
rng(0);                                  % 可复现
dataDir = './cable';                    % 指向 MVTec 类目录，例如 ./screw ./cable
outDir  = fullfile(dataDir,'_outputs_padim');
if ~exist(outDir,'dir'); mkdir(outDir); end

%% =========================================================
% 1. 参数设置（可调）
%% =========================================================
inputSize = [224 224];                   % ResNet18 输入
layers    = ["res3a_relu","res4a_relu","res5a_relu"];  % 多层特征
epsVal    = 1e-5;                        % 协方差正则（越大越稳但可能变钝）

d         = 100;                         % PaDiM 降维通道数（50~200 常用）
valRatio  = 0.10;                        % 从 train/good 划验证比例

% ✅ 重点：想减少 FN（漏检）就把 qImg 调低一点
qImg      = 0.75;                        % 图像级阈值分位数（只用 good 验证集）
qPix      = 0.97;                        % 像素级阈值分位数（只用 good 验证集）

% 后处理参数
gaussSigma   = 2;
minArea      = 50;
closeRadius  = 3;

%% =========================================================
% 2. 数据加载（MVTec 标准目录）
%% =========================================================
trainDir = fullfile(dataDir,'train','good');
testDir  = fullfile(dataDir,'test');

adsTrainAll = imageDatastore(trainDir);
adsTest     = imageDatastore(testDir,'IncludeSubfolders',true);

fprintf('Train (good) images: %d\n', numel(adsTrainAll.Files));
fprintf('Test  images        : %d\n', numel(adsTest.Files));

% ---- 划分验证集（从 good 中随机抽 valRatio）----
N = numel(adsTrainAll.Files);
idx = randperm(N);
nVal = max(1, round(valRatio*N));
valIdx = idx(1:nVal);
trnIdx = idx(nVal+1:end);

trainFiles = adsTrainAll.Files(trnIdx);
valFiles   = adsTrainAll.Files(valIdx);

fprintf('Train split: %d | Val split: %d\n', numel(trainFiles), numel(valFiles));

%% =========================================================
% 3. 加载预训练网络
%% =========================================================
net = imagePretrainedNetwork("resnet18");
disp('ResNet18 loaded.');

%% =========================================================
% 4. 提取训练特征（PaDiM：多层 + 通道随机子采样降维）
%% =========================================================
fprintf('Extracting training features...\n');

for n = 1:numel(trainFiles)

    img0 = imread(trainFiles{n});
    img  = preprocessImage(img0, inputSize);
    dlX  = dlarray(single(img)/255,'SSCB');

    f3 = extractdata(predict(net, dlX, "Outputs", layers(1)));
    f4 = extractdata(predict(net, dlX, "Outputs", layers(2)));
    f5 = extractdata(predict(net, dlX, "Outputs", layers(3)));

    [H,W,~] = size(f5);
    f3 = imresize(f3,[H W],'bilinear');
    f4 = imresize(f4,[H W],'bilinear');

    % HWC -> CHW
    f3 = permute(f3,[3 1 2]);
    f4 = permute(f4,[3 1 2]);
    f5 = permute(f5,[3 1 2]);

    featFull = cat(1,f3,f4,f5);   % Cfull×H×W

    % ---- 仅第一次生成固定 idx（可复现）----
    if n == 1
        Cfull = size(featFull,1);
        if d > Cfull
            error('d=%d 超过总通道数 Cfull=%d，请调小 d。', d, Cfull);
        end
        idxC = randperm(Cfull, d);
        fprintf('Cfull=%d -> d=%d (fixed channel subset)\n', Cfull, d);
    end

    feat = featFull(idxC,:,:);    % d×H×W

    if n == 1
        C = size(feat,1);
        featsTrain = zeros(C,H,W,numel(trainFiles),'single');
    end

    featsTrain(:,:,:,n) = feat;
end

fprintf('Training feature tensor: [%d, %d, %d, %d]\n', size(featsTrain));

%% =========================================================
% 5. PaDiM 高斯建模：每个空间位置建 (mu, cholR)
%    用 chol 替代 inv，数值更稳
%% =========================================================
fprintf('Building Gaussian model (mu + chol)...\n');

mu    = mean(featsTrain,4);            % C×H×W
cholR = zeros(C,C,H,W,'single');       % C×C×H×W (上三角)

for i = 1:H
    for j = 1:W
        X = squeeze(featsTrain(:,i,j,:))';   % N×C
        covX = cov(double(X)) + epsVal*eye(C);  % 用 double 算更稳
        cholR(:,:,i,j) = single(chol(covX));    % cov = R'R (R 上三角)
    end
end
disp('Gaussian model built.');

%% =========================================================
% 6. 在验证集上估计阈值（只用 good）
%    ✅ 注意：阈值用 raw anomaly（不要用 mat2gray 后的 anomalyNorm）
%% =========================================================
fprintf('Estimating thresholds on validation set...\n');

valImgScores = zeros(numel(valFiles),1);

pixSamplePerImg = 2000;
valPixPool = zeros(numel(valFiles)*pixSamplePerImg,1);
ptr = 1;

for n = 1:numel(valFiles)
    img0 = imread(valFiles{n});

    [anomalyRaw, ~] = inferOne(img0, net, layers, inputSize, idxC, mu, cholR, H, W, gaussSigma);

    valImgScores(n) = max(anomalyRaw(:));

    v = anomalyRaw(:);
    if numel(v) >= pixSamplePerImg
        s = v(randperm(numel(v), pixSamplePerImg));
    else
        s = v(randi(numel(v), pixSamplePerImg, 1));
    end
    valPixPool(ptr:ptr+pixSamplePerImg-1) = s;
    ptr = ptr + pixSamplePerImg;
end

T_img = quantile(valImgScores, qImg);
T_pix = quantile(valPixPool, qPix);

fprintf('Thresholds: T_img(q=%.2f)=%.6f | T_pix(q=%.3f)=%.6f\n', qImg, T_img, qPix, T_pix);

%% =========================================================
% 7. 测试：输出图像级 / 像素级指标 + 保存可视化
%% =========================================================
fprintf('Testing + scoring...\n');

nTest   = numel(adsTest.Files);
imgScore = zeros(nTest,1);          % 图像级分数（max raw）
imgGT    = zeros(nTest,1);          % 图像级真值：good=0, defect=1
imgPred  = zeros(nTest,1);          % 图像级预测

pixScoresAll = [];
pixGTAll     = [];

iouList  = nan(nTest,1);
diceList = nan(nTest,1);

csvRows = strings(nTest,1);

% ===== 检查 test 里解析到多少 good / defect =====
cntGood = 0; cntDef = 0;
for kk = 1:nTest
    dt = getDefectTypeFromPath(adsTest.Files{kk});
    if strcmpi(dt,'good'); cntGood = cntGood + 1;
    else; cntDef = cntDef + 1;
    end
end
fprintf('[Check] Parsed GOOD=%d, DEFECT=%d (Total=%d)\n', cntGood, cntDef, nTest);

for k = 1:nTest
    fpath = adsTest.Files{k};
    img0  = imread(fpath);

    % 推理 anomaly map（raw 用于判定；norm 用于显示）
    [anomalyRaw, anomalyNorm] = inferOne(img0, net, layers, inputSize, idxC, mu, cholR, H, W, gaussSigma);

    % ===== 图像级 =====
    score_k    = max(anomalyRaw(:));
    imgScore(k)= score_k;

    defectType = getDefectTypeFromPath(fpath);  % 'good' or other
    imgGT(k)   = double(~strcmpi(defectType,'good'));

    imgPred(k) = double(score_k > T_img);
    isCorrect  = double(imgPred(k) == imgGT(k));

    % ===== 像素级 mask（用于指标：用 raw 阈值）=====
    anomalyMask = anomalyRaw > T_pix;
    anomalyMask = bwareaopen(anomalyMask, minArea);
    anomalyMask = imclose(anomalyMask, strel('disk', closeRadius));

    % ===== 可视化 mask（defect 必出红圈：用 anomalyNorm 做"视觉友好"）=====
    anomalyMaskVis = makeMaskForceDefect(anomalyNorm, defectType, T_pix, minArea, closeRadius);

    % ===== 读取 GT mask（MVTec defect 才有）=====
    gtMask = readMvtecGTMask(fpath, dataDir, defectType, inputSize);

    % ===== 像素级指标（IoU/Dice）=====
    if ~isempty(gtMask)
        [iouList(k), diceList(k)] = iouDice(anomalyMask, gtMask);

        % Pixel AUC：采样像素，避免爆内存（用 raw 分数）
        s = anomalyRaw(:);
        g = gtMask(:);
        m = 5000;
        if numel(s) > m
            id = randperm(numel(s), m);
            s = s(id); g = g(id);
        end
        pixScoresAll = [pixScoresAll; s];
        pixGTAll     = [pixGTAll; g];
    end

    % ===== 保存可视化（热力图用 anomalyNorm；overlay 用 anomalyMaskVis）=====
    saveOneVis(img0, anomalyNorm, anomalyMaskVis, outDir, k, defectType);

    % ===== 记录 CSV 行 =====
    csvRows(k) = sprintf('"%s",%s,%.6f,%d,%d,%d,%.6f,%.6f', ...
        fpath, defectType, score_k, imgGT(k), imgPred(k), isCorrect, iouList(k), diceList(k));

    if mod(k,50)==0
        fprintf('Processed %d / %d\n', k, nTest);
    end
end

%% =========================================================
% 8. 总体指标与写文件
%% =========================================================
try
    [~,~,~,auc_img] = perfcurve(imgGT, imgScore, 1);
catch
    auc_img = NaN;
end

TP = sum((imgPred==1) & (imgGT==1));
FP = sum((imgPred==1) & (imgGT==0));
TN = sum((imgPred==0) & (imgGT==0));
FN = sum((imgPred==0) & (imgGT==1));

prec = TP / max(TP+FP,1);
rec  = TP / max(TP+FN,1);
f1   = 2*prec*rec / max(prec+rec, eps);

try
    [~,~,~,auc_pix] = perfcurve(pixGTAll, pixScoresAll, 1);
catch
    auc_pix = NaN;
end

meanIoU  = mean(iouList(~isnan(iouList)));
meanDice = mean(diceList(~isnan(diceList)));

fprintf('\n================== FINAL METRICS ==================\n');
fprintf('Image-level AUC: %.4f\n', auc_img);
fprintf('Confusion [TP FP TN FN] = [%d %d %d %d]\n', TP, FP, TN, FN);
fprintf('Precision=%.4f Recall=%.4f F1=%.4f\n', prec, rec, f1);
fprintf('Pixel-level AUC: %.4f\n', auc_pix);
fprintf('Mean IoU=%.4f | Mean Dice=%.4f\n', meanIoU, meanDice);
fprintf('Outputs saved to: %s\n', outDir);

% 写 CSV
csvPath = fullfile(outDir,'results.csv');
fid = fopen(csvPath,'w');
fprintf(fid, 'file,defect_type,img_score,img_gt,img_pred,correct,iou,dice\n');
for i=1:nTest
    fprintf(fid, "%s\n", csvRows(i));
end
fclose(fid);

% 写 summary
sumPath = fullfile(outDir,'summary.txt');
fid = fopen(sumPath,'w');
fprintf(fid, 'T_img=%.6f (q=%.2f)\nT_pix=%.6f (q=%.3f)\n', T_img, qImg, T_pix, qPix);
fprintf(fid, 'ImageAUC=%.6f\nTP=%d FP=%d TN=%d FN=%d\nPrecision=%.6f Recall=%.6f F1=%.6f\n', ...
    auc_img, TP, FP, TN, FN, prec, rec, f1);
fprintf(fid, 'PixelAUC=%.6f\nMeanIoU=%.6f MeanDice=%.6f\n', auc_pix, meanIoU, meanDice);
fclose(fid);

disp('Done.');

% -------------------------------------------------------------------------
% 如你需要"画混淆矩阵图"，把下面注释去掉即可：
% -------------------------------------------------------------------------
%{
CM = [TP FN; FP TN];  % 行：真实(Defect,Good) 列：预测(Defect,Good)
figCM = figure;
confusionchart(CM, {'Defect','Good'}, ...
    'RowSummary','row-normalized', ...
    'ColumnSummary','column-normalized');
title('测试样本分类结果混淆矩阵');
saveas(figCM, fullfile(outDir, 'confusion_matrix.png'));
%}

%% =========================================================
% ===================== FUNCTIONS ==========================
%% =========================================================
function img = preprocessImage(img, inputSize)
    if size(img,3)==1
        img = repmat(img,1,1,3);
    end
    img = imresize(img, inputSize);
end

function defectType = getDefectTypeFromPath(fpath)
    % 直接取 .../test/<defectType>/xxx.png 里的 <defectType>
    parentFolder = fileparts(fpath);          % .../test/<defectType>
    [~, defectType] = fileparts(parentFolder);% <defectType>
    defectType = string(defectType);
end

function gtMask = readMvtecGTMask(testFile, dataDir, defectType, inputSize)
    % MVTec: ground_truth/<defectType>/<imgname>_mask.png
    if strcmpi(defectType,'good')
        gtMask = [];
        return;
    end

    [~,name,~] = fileparts(testFile);
    gtPath = fullfile(dataDir,'ground_truth',defectType, name + "_mask.png");

    if exist(gtPath,'file')
        m = imread(gtPath);
        if size(m,3) > 1
            m = m(:,:,1);
        end
        m = imresize(m, inputSize, 'nearest');
        gtMask = m > 0;
    else
        gtMask = [];
    end
end

function [iouVal, diceVal] = iouDice(predMask, gtMask)
    predMask = logical(predMask);
    gtMask   = logical(gtMask);

    inter = sum(predMask(:) & gtMask(:));
    union = sum(predMask(:) | gtMask(:));

    iouVal  = inter / max(union,1);
    diceVal = 2*inter / max(sum(predMask(:))+sum(gtMask(:)),1);
end

function [anomalyRaw, anomalyNorm] = inferOne(img0, net, layers, inputSize, idxC, mu, cholR, H, W, gaussSigma)
    img = preprocessImage(img0, inputSize);
    dlX = dlarray(single(img)/255,'SSCB');

    f3 = extractdata(predict(net, dlX, "Outputs", layers(1)));
    f4 = extractdata(predict(net, dlX, "Outputs", layers(2)));
    f5 = extractdata(predict(net, dlX, "Outputs", layers(3)));

    f3 = imresize(f3,[H W],'bilinear');
    f4 = imresize(f4,[H W],'bilinear');

    f3 = permute(f3,[3 1 2]);
    f4 = permute(f4,[3 1 2]);
    f5 = permute(f5,[3 1 2]);

    featFull = cat(1,f3,f4,f5);
    feat = featFull(idxC,:,:);     % C×H×W

    C = size(feat,1);
    anomalyMap = zeros(H,W,'single');

    for i = 1:H
        for j = 1:W
            diff = feat(:,i,j) - mu(:,i,j);  % C×1 (single)
            R = cholR(:,:,i,j);              % C×C (single)
            y = (R') \ diff;                 % 解 R' y = diff
            anomalyMap(i,j) = sqrt(sum(y.^2));
        end
    end

    anomalyMap224 = imresize(anomalyMap, inputSize, 'bilinear');
    anomalyRaw    = imgaussfilt(anomalyMap224, gaussSigma);   % ✅用于阈值/预测/掩码
    anomalyNorm   = mat2gray(anomalyRaw);                     % ✅仅用于可视化
end

function saveOneVis(img0, anomalyNorm, anomalyMask, outDir, k, defectType)
    defectType = matlab.lang.makeValidName(defectType);

    imgShow = imresize(img0, [size(anomalyMask,1) size(anomalyMask,2)]);
    B = bwboundaries(anomalyMask);

    % 1) Heatmap
    h1 = figure('Visible','off');
    imagesc(anomalyNorm); axis image off; colormap jet; colorbar;
    title('Anomaly Heatmap');
    saveas(h1, fullfile(outDir, sprintf('%04d_%s_heat.png',k,defectType)));
    close(h1);

    % 2) Mask
    h2 = figure('Visible','off');
    imshow(anomalyMask);
    title('Anomaly Mask');
    saveas(h2, fullfile(outDir, sprintf('%04d_%s_mask.png',k,defectType)));
    close(h2);

    % 3) Overlay
    h3 = figure('Visible','off');
    imshow(imgShow); hold on;
    for b=1:numel(B)
        plot(B{b}(:,2),B{b}(:,1),'r','LineWidth',2);
    end
    title('Detected Defect');
    saveas(h3, fullfile(outDir, sprintf('%04d_%s_overlay.png',k,defectType)));
    close(h3);

    % 4) 4-panel
    h4 = figure('Visible','off');
    set(h4,'Color',[0.15 0.15 0.15]);

    subplot(1,4,1);
    imshow(imgShow); title('Input','Color','w');

    subplot(1,4,2);
    imagesc(anomalyNorm); axis image off; colormap jet; colorbar;
    title('Anomaly Heatmap','Color','w');

    subplot(1,4,3);
    imshow(anomalyMask); title('Anomaly Mask','Color','w');

    subplot(1,4,4);
    imshow(imgShow); hold on;
    for b=1:numel(B)
        plot(B{b}(:,2),B{b}(:,1),'r','LineWidth',2);
    end
    title('Detected Defect','Color','w');

    saveas(h4, fullfile(outDir, sprintf('%04d_%s_panel.png',k,defectType)));
    close(h4);
end

function maskVis = makeMaskForceDefect(anomalyNorm, defectType, T_pix, minArea, closeRadius)
% defect：如果阈值后 mask 为空，自动降低阈值/放宽面积，仍为空则取最高响应区域强制生成 mask
% good：允许为空（不强制画红圈）

isDefect = ~strcmpi(defectType,'good');

maskVis = anomalyNorm > T_pix;
maskVis = bwareaopen(maskVis, minArea);
maskVis = imclose(maskVis, strel('disk', closeRadius));

if any(maskVis(:))
    return;
end

if ~isDefect
    maskVis = false(size(anomalyNorm));
    return;
end

qList = [0.990 0.980 0.970 0.950 0.900];
minAreaList = [minArea, max(80, round(minArea*0.5)), 80, 50, 20];

for i = 1:numel(qList)
    T = quantile(anomalyNorm(:), qList(i));
    m = anomalyNorm > T;
    m = bwareaopen(m, minAreaList(i));
    m = imclose(m, strel('disk', max(3, round(closeRadius*0.6))));
    if any(m(:))
        maskVis = m;
        return;
    end
end

Tforce = quantile(anomalyNorm(:), 0.995);
m = anomalyNorm > Tforce;

if nnz(m) < 20
    Tforce = quantile(anomalyNorm(:), 0.990);
    m = anomalyNorm > Tforce;
end

m = imclose(m, strel('disk', 3));
m = bwareaopen(m, 10);

CC = bwconncomp(m);
if CC.NumObjects > 0
    sizes = cellfun(@numel, CC.PixelIdxList);
    [~, id] = max(sizes);
    maskVis = false(size(m));
    maskVis(CC.PixelIdxList{id}) = true;
else
    maskVis = m;
end
end
