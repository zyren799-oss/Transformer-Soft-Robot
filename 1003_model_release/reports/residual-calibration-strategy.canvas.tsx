import {
  BarChart,
  Callout,
  Card,
  CardBody,
  CardHeader,
  Grid,
  H1,
  H2,
  H3,
  LineChart,
  Pill,
  Row,
  Stack,
  Stat,
  Text,
  useHostTheme,
} from "cursor/canvas";

const disks = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"];
const uiucPullDiskP90 = [3.22, 4.10, 2.82, 4.81, 3.48, 5.02, 13.85, 12.46, 5.30, 0.0];
const data0429PullDiskP90 = [2.47, 2.64, 2.11, 3.79, 4.10, 5.38, 4.02, 4.33, 2.71, 0.0];
const target = disks.map(() => 5.4);

export default function ResidualCalibrationStrategy() {
  const theme = useHostTheme();
  return (
    <Stack gap={20} style={{ padding: 24, maxWidth: 1160, margin: "0 auto", color: theme.text.primary }}>
      <Stack gap={6}>
        <Row align="center" justify="space-between" wrap>
          <H1>末端残差校准：可行路径与边界</H1>
          <Pill active size="sm">严格交叉验证</Pill>
        </Row>
        <Text tone="secondary">
          冻结大容量新模型，用10维末端位姿残差拟合一个岭回归形状修正层。在线只需要网络输出和末端位置/方向；完整碟片位置只在离线校准阶段使用。
        </Text>
      </Stack>

      <Callout tone="info" title="对已标定旋转组合，两个数据集的 pooled P90 都能达到5.4 mm">
        留出整个拉绳长度档位时，UIUC/Gatech 为5.295 mm，0429为3.801 mm。测试样本从未进入该折的残差拟合。
      </Callout>

      <Grid columns={4} gap={18}>
        <Stat value="5.295 mm" label="UIUC 已标定角度族 P90" tone="success" />
        <Stat value="3.801 mm" label="0429 已标定角度族 P90" tone="success" />
        <Stat value="10.050 mm" label="UIUC 全新角度族 P90" tone="danger" />
        <Stat value="6.325 mm" label="0429 全新角度族 P90" tone="warning" />
      </Grid>

      <Grid columns="1fr 1fr" gap={20} align="start">
        <Card>
          <CardHeader trailing="单位：mm">方案对比</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>不同状态估计方法的 pooled P90</H3>
              <Text size="small" tone="tertiary">Y 轴：所有移动碟片三维误差 P90（mm）；X 轴：数据集</Text>
              <BarChart
                categories={["UIUC/Gatech", "0429"]}
                series={[
                  { name: "第2层隐藏优化", data: [5.40, 10.44], tone: "danger" },
                  { name: "残差校准：已见角度族", data: [5.30, 3.80], tone: "success" },
                  { name: "残差校准：全新角度族", data: [10.05, 6.32], tone: "warning" },
                  { name: "目标", data: [5.4, 5.4], tone: "info" },
                ]}
                height={340}
                valueSuffix=" mm"
                beginAtZero
              />
              <Text size="small" tone="quaternary">
                Source: UIUC/Gatech n=8；0429 n=35。所有数字均为交叉验证折外预测。
              </Text>
            </Stack>
          </CardBody>
        </Card>

        <Card>
          <CardHeader trailing="已见角度族">逐碟片检查</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>留出拉绳档位时的各 Disk P90</H3>
              <Text size="small" tone="tertiary">Y 轴：逐 Disk P90（mm）；X 轴：moving disk ID</Text>
              <LineChart
                categories={disks}
                series={[
                  { name: "UIUC/Gatech", data: uiucPullDiskP90, tone: "warning" },
                  { name: "0429", data: data0429PullDiskP90, tone: "success" },
                  { name: "5.4 mm 目标", data: target, tone: "info" },
                ]}
                height={340}
                valueSuffix=" mm"
                beginAtZero
              />
              <Text size="small" tone="quaternary">
                0429 每个 Disk 均达到目标；UIUC pooled P90 达标，但 Disk7、Disk8 仍分别为13.85和12.46 mm。
              </Text>
            </Stack>
          </CardBody>
        </Card>
      </Grid>

      <Grid columns="0.9fr 1.1fr" gap={20} align="start">
        <Stack gap={10}>
          <H2>在线计算链</H2>
          <Card>
            <CardBody>
              <Stack gap={8}>
                <Text weight="semibold">1. 大模型给出形状与末端方向先验</Text>
                <Text weight="semibold">2. 计算实测末端与先验的10维残差特征</Text>
                <Text weight="semibold">3. 岭回归输出10个碟片的系统残差</Text>
                <Text weight="semibold">4. 用平滑二次权重精确锚定实测末端位置</Text>
              </Stack>
            </CardBody>
          </Card>
        </Stack>

        <Stack gap={10}>
          <H2>结论与下一步</H2>
          <Callout tone="warning" title="关键不是继续加大网络，而是补足实物域校准覆盖">
            对完全没见过的旋转组合，两个数据集仍未达标。这说明现有43组实物数据不足以学习跨旋转组合的系统形变规律。
          </Callout>
          <Callout tone="info" title="推荐采集设计">
            挑选覆盖整条机械臂近端、中段、远端的代表性旋转组合，每个组合采5–6个拉绳长度；用这些记录训练残差层，再保留整条新旋转轨迹作为最终盲测。
          </Callout>
          <Text size="small" tone="tertiary">
            当前特征形式和正则参数也在现有数据上探索过，因此必须用新采集轨迹确认，不能把本页结果当最终验收。
          </Text>
        </Stack>
      </Grid>
    </Stack>
  );
}
