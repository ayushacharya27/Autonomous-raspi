#define BUF_SIZE 32

const int m1 = 3;
const int m2 = 5;
const int m3 = 6;
const int m4 = 9;

char buffer[BUF_SIZE];
int bufIndex = 0;

unsigned long lastCmdTime = 0;
const int timeout = 300;

void setup()
{
  Serial.begin(115200);

  pinMode(m1, OUTPUT);
  pinMode(m2, OUTPUT);
  pinMode(m3, OUTPUT);
  pinMode(m4, OUTPUT);
}

void loop()
{
  readSerial();

  if (millis() - lastCmdTime > timeout)
  {
    stop_motors();
  }
}

void readSerial()
{
  while (Serial.available())
  {
    char c = Serial.read();

    if (c == '\n')
    {
      buffer[bufIndex] = '\0';
      processCommand(buffer);
      bufIndex = 0;
    }
    else if (bufIndex < BUF_SIZE - 1)
    {
      buffer[bufIndex++] = c;
    }
  }
}

void processCommand(char *cmd)
{
  int x, y;

  if (sscanf(cmd, "%d,%d", &x, &y) == 2)
  {
    lastCmdTime = millis();

    int pwm = map(abs(x), 0, 100, 0, 255);

    if (y > 15)
      left(pwm);
    else if (y < -15)
      right(pwm);
    else if (x > 10)
      forward(pwm);
    else if (x < -10)
      back(pwm);
    else
      stop_motors();
  }
}

void forward(int pwm)
{
  analogWrite(m2, pwm);
  analogWrite(m1, 0);
  analogWrite(m4, pwm);
  analogWrite(m3, 0);
}

void back(int pwm)
{
  analogWrite(m1, pwm);
  analogWrite(m2, 0);
  analogWrite(m3, pwm);
  analogWrite(m4, 0);
}

void left(int pwm)
{
  analogWrite(m1, pwm);
  analogWrite(m2, 0);
  analogWrite(m4, pwm);
  analogWrite(m3, 0);
}

void right(int pwm)
{
  analogWrite(m2, pwm);
  analogWrite(m1, 0);
  analogWrite(m3, pwm);
  analogWrite(m4, 0);
}

void stop_motors()
{
  analogWrite(m1, 0);
  analogWrite(m2, 0);
  analogWrite(m3, 0);
  analogWrite(m4, 0);
}