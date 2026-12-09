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
  Table,
  Text,
  useHostTheme,
} from "cursor/canvas";

const disks = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"];
const uiucDiskP90 = [2.92, 5.74, 8.91, 12.08, 13.52, 10.07, 8.32, 7.56, 4.03, 0.04];
const data0429DiskP90 = [2.27, 3.63, 4.13, 5.42, 6.24, 6.63, 7.16, 5.51, 3.64, 0.03];
const target = disks.map(() => 5.4);

export default function NewTrainingOldDataResults() {
  const theme = useHostTheme();
  return (
    <Stack gap={20} style={{ padding: 24, maxWidth: 1180, margin: "0 auto", color: theme.text.primary }}>
      <Stack gap={6}>
        <Row align="center" justify="space-between" wrap>
          <H1>新训练方法 × 旧物理数据</H1>
          <Pill active size="sm">6层几何约束 Transformer</Pill>
        </Row>
        <Text tone="secondary">
          保持逐段输出、长度/切线/曲率损失和独立朝向头不变，仅将训练源替换为旧 PCS/Cosserat 数据。网络规模为320维、8头、6层。
        </Text>
      </Stack>

      <Callout tone="info" title="训练方法有效，但实物泛化主要由物理数据源决定">
        新方法在旧物理测试集上显著超过旧纯位置网络；换到实物后，它接近0429，却远离UIUC/Gatech。两个实物数据集对应的域偏差方向不同。
      </Callout>

      <Grid columns={4} gap={18}>
        <Stat value="0.416 mm" label="旧物理数据坐标 RMSE" tone="success" />
        <Stat value="1.044 mm" label="旧物理数据碟片 P90" tone="success" />
        <Stat value="5.539 mm" label="0429 反演 P90" tone="warning" />
        <Stat value="9.345 mm" label="UIUC 反演 P90" tone="danger" />
      </Grid>

      <Grid columns="1fr 1fr" gap={20} align="start">
        <Card>
          <CardHeader trailing="各自物理测试集">前向替代能力</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>合成测试集三维误差 P90</H3>
              <Text size="small" tone="tertiary">Y 轴：欧氏误差 P90（mm）；X 轴：模型与训练数据</Text>
              <BarChart
                categories={["旧纯位置 / 旧数据", "新方法 / 旧数据", "新方法 / 新数据"]}
                series={[
                  { name: "所有碟片", data: [1.65, 1.04, 1.56], tone: "success" },
                  { name: "末端", data: [3.23, 2.08, 3.20], tone: "warning" },
                ]}
                height={330}
                valueSuffix=" mm"
                beginAtZero
              />
              <Text size="small" tone="quaternary">
                Source: 各模型对应物理生成器的独立测试划分；不同物理数据集难度并不完全相同。
              </Text>
            </Stack>
          </CardBody>
        </Card>

        <Card>
          <CardHeader trailing="Encoder 第2层">实物状态估计</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>末端位姿反演后的形状误差 P90</H3>
              <Text size="small" tone="tertiary">Y 轴：pooled P90（mm）；X 轴：实物数据集</Text>
              <BarChart
                categories={["UIUC/Gatech", "0429"]}
                series={[
                  { name: "新物理数据训练", data: [5.40, 10.44], tone: "info" },
                  { name: "旧物理数据训练", data: [9.35, 5.54], tone: "warning" },
                  { name: "5.4 mm 目标", data: [5.4, 5.4], tone: "success" },
                ]}
                height={330}
                valueSuffix=" mm"
                beginAtZero
              />
              <Text size="small" tone="quaternary">
                Source: UIUC/Gatech n=8；0429 n=35；每条样本使用自身末端位置和方向优化300步。
              </Text>
            </Stack>
          </CardBody>
        </Card>
      </Grid>

      <Grid columns="1.15fr 0.85fr" gap={20} align="start">
        <Card>
          <CardHeader trailing="旧数据训练的新模型">逐碟片实物结果</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>第2层反演后各 Disk 三维误差 P90</H3>
              <Text size="small" tone="tertiary">Y 轴：逐 Disk P90（mm）；X 轴：moving disk ID</Text>
              <LineChart
                categories={disks}
                series={[
                  { name: "UIUC/Gatech", data: uiucDiskP90, tone: "danger" },
                  { name: "0429", data: data0429DiskP90, tone: "warning" },
                  { name: "5.4 mm 目标", data: target, tone: "success" },
                ]}
                height={340}
                valueSuffix=" mm"
                beginAtZero
              />
              <Text size="small" tone="quaternary">
                UIUC 误差集中在 Disk3–Disk8；0429 主要由 Disk5–Disk8 拉高。
              </Text>
            </Stack>
          </CardBody>
        </Card>

        <Stack gap={10}>
          <H2>关键比较</H2>
          <Table
            headers={["测试项", "旧数据训练", "新数据训练"]}
            rows={[
              ["UIUC 直接 P90", "56.96 mm", "23.34 mm"],
              ["UIUC 反演 P90", "9.35 mm", "5.40 mm"],
              ["0429 直接 P90", "34.29 mm", "64.45 mm"],
              ["0429 反演 P90", "5.54 mm", "10.44 mm"],
            ]}
            columnAlign={["left", "right", "right"]}
            striped
          />
          <Callout tone="warning" title="不能用一套未标定物理数据同时覆盖两个实物域">
            旧数据训练模型与0429几乎匹配，新数据训练模型与UIUC更接近。继续只改神经网络容量不会消除这种反向关系。
          </Callout>
          <Callout tone="info" title="下一步应做物理参数与实物域标定">
            最合理的方向是为目标机械臂识别刚度、绳索偏置、零位和坐标变换，再用标定后的物理模型重新采集训练数据。
          </Callout>
        </Stack>
      </Grid>
    </Stack>
  );
}
